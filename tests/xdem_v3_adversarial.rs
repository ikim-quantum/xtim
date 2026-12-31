//! `xdem 3` adversarial regression matrix.
//!
//! Every case runs a shared harness on top of its case-specific assertions:
//!   * standalone validation (§5.1, §5.2, and §5.3 when `R2b` is advertised),
//!   * canonical text and binary-cache round trips,
//!   * uncorrected outcome-law equivalence against the legacy `xdem 1` compiler,
//!   * `lower_to_v1()` law equivalence and canonical-predicate consistency,
//!   * all three sampler backends (law membership, thread independence, exact distributions),
//!   * `None` / `R2b` / `Optimal` scoring differentials against the legacy scorer,
//!   * `CausalShotV3` out-of-order toggles with exact conditional-law audits.

use std::collections::HashMap;

use xtim_rs::sampler::{XdemSampler, DEFAULT_CACHE_CAP};
use xtim_rs::xdem3::causal::CausalModelV3;
use xtim_rs::xdem3::sampler::{Backend, SamplerV3};
use xtim_rs::xdem3::scoring::ScorerV3;
use xtim_rs::xdem3::{bin, elim, lower, text, validate, xor_reduce};
use xtim_rs::xdem3::{compile_stim_to_xdem3, CompileV3Options, FactoredXdem};
use xtim_rs::{compose, law, CausalModel, CompileOptions, Correction, FaultSite, Law, LinesAction, PauliBasis};

type FaultKey = (FaultSite2, Vec<(usize, u8)>);

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum FaultSite2 {
    Noise(usize, usize),
    Readout(usize),
}

fn key_of(site: FaultSite, pauli: &[(usize, PauliBasis)]) -> FaultKey {
    let s = match site {
        FaultSite::Noise { site, slot } => FaultSite2::Noise(site, slot),
        FaultSite::Readout { record } => FaultSite2::Readout(record),
    };
    let p = if matches!(s, FaultSite2::Readout(_)) {
        Vec::new()
    } else {
        pauli.iter().map(|&(q, b)| (q, b as u8)).collect()
    };
    (s, p)
}

struct Pair {
    v3: FactoredXdem,
    legacy: xtim_rs::XdemFile,
    /// Per physical fault: (legacy line, v3 line).
    faults: Vec<(Option<usize>, Option<u32>)>,
}

fn compile_pair(text: &str) -> Pair {
    compile_pair_opt(text, false)
}

fn compile_pair_opt(text: &str, handles: bool) -> Pair {
    let c = compile_stim_to_xdem3(text, CompileV3Options { trace: true, handles, ..Default::default() })
        .expect("xdem3 compile");
    let lm = CausalModel::compile(text, CompileOptions::default()).expect("legacy compile");
    let mut mine: HashMap<FaultKey, Option<u32>> = HashMap::new();
    for t in &c.trace {
        mine.insert(key_of(t.site, &t.pauli), t.line);
    }
    let mut faults = Vec::new();
    for fl in &lm.faults {
        let k = key_of(fl.site, &fl.pauli);
        let m = mine.get(&k).unwrap_or_else(|| panic!("fault {k:?} missing from the xdem3 trace"));
        faults.push((fl.line, *m));
    }
    assert_eq!(c.trace.len(), lm.faults.len(), "trace sizes differ");
    Pair { v3: c.model, legacy: lm.file, faults }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Compare uncorrected outcome laws of both models on fault subsets.
fn check_laws(p: &Pair, subsets: &[Vec<usize>]) {
    let ax = p.v3.resolve_axes();
    let dense = xtim_rs::xdem3::law::dense_axes(&p.v3, &ax);
    for s in subsets {
        let mut li: Vec<i32> = Vec::new();
        let mut mi: Vec<u32> = Vec::new();
        for &f in s {
            if let Some(l) = p.faults[f].0 {
                li.push(l as i32);
            }
            if let Some(l) = p.faults[f].1 {
                mi.push(l);
            }
        }
        let lc = compose(&p.legacy, &li).unwrap();
        let ll = law(&p.legacy, &lc).unwrap();
        let mc = p.v3.compose_ref(&mi).unwrap();
        let ml = xtim_rs::xdem3::law::law_of(&p.v3, &dense, &xtim_rs::xdem3::law::composed_dense(&p.v3, &mc))
            .unwrap();
        assert_eq!(ll, ml, "law mismatch for fault subset {s:?} (legacy lines {li:?}, v3 lines {mi:?})");
    }
}

fn random_subsets(n: usize, count: usize, max_k: usize, seed: u64) -> Vec<Vec<usize>> {
    let mut r = Rng(seed);
    let mut out = Vec::new();
    for i in 0..n.min(400) {
        out.push(vec![i]);
    }
    for _ in 0..count {
        let k = 1 + r.below(max_k);
        out.push((0..k).map(|_| r.below(n)).collect());
    }
    out
}

fn read_corpus_circuit(name: &str) -> Option<String> {
    let dir = std::path::PathBuf::from(std::env::var_os("XTIM_CORPUS_DIR")?);
    std::fs::read_to_string(dir.join(format!("{name}.stim"))).ok()
}

#[test]
fn corpus_small_law_equivalence() {
    for name in [
        "ccz_toy_obs",
        "ex422_obs",
        "ch_cultivation",
        "cultivation_d3",
        "code_switching",
        "distillation_15_1_3",
        "cultivation_d5",
        "surgery_d3",
    ] {
        let Some(text) = read_corpus_circuit(name) else {
            eprintln!("corpus circuit {name} not available; skipping");
            continue;
        };
        let p = compile_pair(&text);
        let subs = random_subsets(p.faults.len(), 600, 6, 0xC0FFEE ^ name.len() as u64);
        check_laws(&p, &subs);
        eprintln!("{name}: {} faults, {} subsets OK", p.faults.len(), subs.len());
    }
}

/// `lower_to_v1()` must be outcome-law equivalent to the factored model on every fired subset.
fn check_lowering(v3: &FactoredXdem, count: usize, max_k: usize, seed: u64) {
    xtim_rs::xdem3::validate::validate(v3, true, false).expect("validate --flat");
    let low = xtim_rs::xdem3::lower::lower_to_v1(v3).expect("lower_to_v1");
    let text = xtim_rs::emit(&low.file);
    let mut streamed = Vec::new();
    xtim_rs::xdem3::lower::lower_to_v1_text(v3, &mut streamed).unwrap();
    assert_eq!(text.as_bytes(), &streamed[..], "streamed lowering differs from materialised lowering");
    let v1 = xtim_rs::parse(&text).expect("lowered xdem 1 parses");
    let ax = v3.resolve_axes();
    let dense = xtim_rs::xdem3::law::dense_axes(v3, &ax);
    let m = v3.num_lines();
    if m == 0 {
        return;
    }
    let mut r = Rng(seed);
    for t in 0..count {
        let k = if t < m.min(200) { 1 } else { 1 + r.below(max_k) };
        let ids: Vec<u32> = if t < m.min(200) { vec![t as u32] } else { (0..k).map(|_| r.below(m) as u32).collect() };
        let li: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
        let lc = compose(&v1, &li).unwrap();
        let ll = law(&v1, &lc).unwrap();
        let mc = v3.compose_ref(&ids).unwrap();
        let ml = xtim_rs::xdem3::law::law_of(v3, &dense, &xtim_rs::xdem3::law::composed_dense(v3, &mc)).unwrap();
        assert_eq!(ll, ml, "lowered law mismatch for v3 lines {ids:?}");
    }
}

#[test]
fn corpus_small_lowering_equivalence() {
    for name in [
        "ccz_toy_obs",
        "ex422_obs",
        "ch_cultivation",
        "cultivation_d3",
        "code_switching",
        "distillation_15_1_3",
        "cultivation_d5",
        "surgery_d3",
    ] {
        let Some(text) = read_corpus_circuit(name) else {
            eprintln!("corpus circuit {name} not available; skipping");
            continue;
        };
        let c = compile_stim_to_xdem3(&text, CompileV3Options::default()).expect("compile");
        check_lowering(&c.model, 700, 6, 0xBEEF ^ name.len() as u64);
        eprintln!("{name}: lowering OK");
    }
}

// =================================================================================================
// Shared harness
// =================================================================================================

fn bit(w: &[u64], j: usize) -> bool {
    (w[j >> 6] >> (j & 63)) & 1 != 0
}

fn highest(w: &[u64]) -> Option<usize> {
    (0..w.len()).rev().find(|&i| w[i] != 0).map(|i| i * 64 + 63 - w[i].leading_zeros() as usize)
}

/// Is the packed outcome `row` in the support of `l`?
fn in_law(l: &Law, row: &[u64]) -> bool {
    let nw = l.offset.w.len();
    let mut t: Vec<u64> = (0..nw).map(|w| row.get(w).copied().unwrap_or(0) ^ l.offset.w[w]).collect();
    // Coins are in reduced echelon form with distinct highest bits.
    for c in &l.coins {
        if let Some(p) = highest(&c.w) {
            if bit(&t, p) {
                for w in 0..nw {
                    t[w] ^= c.w[w];
                }
            }
        }
    }
    t.iter().all(|&x| x == 0)
}

/// Is there an outcome in the support of `l` that agrees with `row` on its first `cur` bits?
/// (`d + o <= 64` only.)
fn prefix_in_law(l: &Law, row: u64, cur: usize) -> bool {
    let mask = if cur >= 64 { u64::MAX } else { (1u64 << cur) - 1 };
    let mut basis: Vec<u64> = Vec::new();
    for c in &l.coins {
        let mut v = c.w[0] & mask;
        for &b in &basis {
            if v & (1u64 << (63 - b.leading_zeros())) != 0 {
                v ^= b;
            }
        }
        if v != 0 {
            basis.push(v);
        }
    }
    let mut t = (row ^ l.offset.w[0]) & mask;
    // Reduce by the (not necessarily reduced) echelon basis, highest pivots first.
    basis.sort_unstable_by(|a, b| b.cmp(a));
    let mut ech: Vec<u64> = Vec::new();
    for mut v in basis {
        for &b in &ech {
            if v & (1u64 << (63 - b.leading_zeros())) != 0 {
                v ^= b;
            }
        }
        if v != 0 {
            ech.push(v);
        }
    }
    for &b in &ech {
        if t & (1u64 << (63 - b.leading_zeros())) != 0 {
            t ^= b;
        }
    }
    t == 0
}

fn all_subsets(n: usize, max_k: usize) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = vec![Vec::new()];
    let mut cur: Vec<Vec<usize>> = vec![Vec::new()];
    for _ in 0..max_k {
        let mut next = Vec::new();
        for s in &cur {
            let lo = s.last().map_or(0, |&x| x + 1);
            for x in lo..n {
                let mut t = s.clone();
                t.push(x);
                next.push(t);
            }
        }
        out.extend(next.iter().cloned());
        cur = next;
    }
    out
}

fn check_roundtrips(v3: &FactoredXdem) {
    let t1 = text::emit_string(v3);
    let back = text::parse_str(&t1).expect("canonical text parses");
    assert_eq!(text::emit_string(&back), t1, "text emit/parse is not a fixed point");
    validate::validate_load(&back).expect("round-tripped model validates");
    let meta = bin::CacheMeta { flags: bin::FLAG_VALIDATED, src_hash: bin::hash_bytes(t1.as_bytes()), opts: 1, compiler: 0 };
    let blob = bin::encode(v3, meta);
    let (fb, mb) = bin::decode(&blob).expect("binary cache decodes");
    assert_eq!(text::emit_string(&fb), t1, "binary cache round trip changed the model");
    assert_eq!((mb.flags, mb.src_hash, mb.opts, mb.compiler), (meta.flags, meta.src_hash, 1, bin::COMPILER_ID));
    // Corruption must be detected: flipped payload byte, truncation, wrong magic, wrong version.
    if blob.len() > 160 {
        let mut bad = blob.clone();
        let mid = 140 + (blob.len() - 150) / 2;
        bad[mid] ^= 0x40;
        assert!(bin::decode(&bad).is_err(), "corrupted cache accepted");
        assert!(bin::decode(&blob[..blob.len() - 9]).is_err(), "truncated cache accepted");
    }
    let mut bad = blob.clone();
    bad[0] ^= 1;
    assert!(bin::decode(&bad).is_err(), "bad magic accepted");
    let mut bad = blob.clone();
    bad[8] ^= 2;
    assert!(bin::decode(&bad).is_err(), "bad version accepted");
    let (any, meta2) = bin::load_any(&blob).unwrap();
    assert!(meta2.is_some() && text::emit_string(&any) == t1);
    let (any, meta2) = bin::load_any(t1.as_bytes()).unwrap();
    assert!(meta2.is_none() && text::emit_string(&any) == t1);
}

/// Canonical predicates of the factored model must agree with the legacy predicates evaluated on
/// its `lower_to_v1()` image.
fn check_predicates(v3: &FactoredXdem) {
    let low = lower::lower_to_v1(v3).expect("lower_to_v1").file;
    let ls = XdemSampler::new(low, DEFAULT_CACHE_CAP).expect("legacy sampler on the lowered model");
    assert_eq!(ls.num_rotating(), v3.num_rotating(), "num_rotating");
    assert_eq!(ls.late_axes().to_vec(), v3.late_axes(), "late_axes");
    assert_eq!(ls.invisible_residues(), v3.invisible_residues(), "invisible_residues");
    assert_eq!(ls.r2b_available().0, v3.r2b_predicates().0, "r2b predicates: legacy {:?} v3 {:?}", ls.r2b_available(), v3.r2b_predicates());
    for i in 0..v3.num_lines().min(500) {
        let _ = v3.line_rotates(i);
    }
}

fn outcome_of(dets: &[u8], obs: &[u8], d: usize, o: usize) -> u64 {
    let mut x = 0u64;
    for j in 0..d {
        if (dets[j >> 3] >> (j & 7)) & 1 != 0 {
            x |= 1u64 << j;
        }
    }
    for k in 0..o {
        if (obs[k >> 3] >> (k & 7)) & 1 != 0 {
            x |= 1u64 << (d + k);
        }
    }
    x
}

/// Exact outcome distribution of a tiny model: mixture over all fired subsets of the reference laws.
fn exact_distribution(v3: &FactoredXdem) -> HashMap<u64, f64> {
    let live: Vec<u32> = (0..v3.num_lines() as u32).filter(|&i| v3.line_p[i as usize] > 0.0).collect();
    assert!(live.len() <= 14 && v3.d + v3.o <= 60);
    let mut dist: HashMap<u64, f64> = HashMap::new();
    for mask in 0u32..(1u32 << live.len()) {
        let mut pr = 1.0f64;
        let mut ids = Vec::new();
        for (b, &l) in live.iter().enumerate() {
            let p = v3.line_p[l as usize];
            if (mask >> b) & 1 != 0 {
                pr *= p;
                ids.push(l);
            } else {
                pr *= 1.0 - p;
            }
        }
        if pr == 0.0 {
            continue;
        }
        let l = v3.law_ref(&ids).unwrap();
        let k = l.coins.len();
        assert!(k <= 16);
        let w = pr / (1u64 << k) as f64;
        for c in 0u32..(1u32 << k) {
            let mut x = l.offset.w.first().copied().unwrap_or(0);
            for (b, coin) in l.coins.iter().enumerate() {
                if (c >> b) & 1 != 0 {
                    x ^= coin.w[0];
                }
            }
            *dist.entry(x).or_insert(0.0) += w;
        }
    }
    dist
}

fn check_samplers(name: &str, v3: &FactoredXdem, dist: bool, seed: u64) {
    // Auto with a shots hint: long runs move to FlatDense exactly when the model is
    // flat-lowerable (all test models are far below the dense-table bound).
    let long_run = SamplerV3::with_shots(v3, Backend::Auto, u64::MAX / 8).unwrap();
    assert_eq!(
        long_run.backend_name() == "flat",
        validate::validate_flat(v3).is_ok(),
        "{name}: Auto backend for a long run"
    );
    let (d, o, m) = (v3.d, v3.o, v3.num_lines());
    let mut r = Rng(seed ^ 0x5A17);
    let mut hashes = Vec::new();
    for backend in [Backend::Bitsliced, Backend::Sparse] {
        let mut s = SamplerV3::new(v3, backend).expect("factored sampler");
        if m > 0 {
            for t in 0..(m.min(120) + 150) {
                let ids: Vec<u32> = if t < m.min(120) {
                    vec![t as u32]
                } else {
                    (0..1 + r.below(5)).map(|_| r.below(m) as u32).collect()
                };
                let mut red = ids.clone();
                xor_reduce(&mut red);
                let l = v3.law_ref(&red).unwrap();
                for rep in 0..3u64 {
                    let row = s.sample_fired(&ids, seed.wrapping_add(t as u64 * 7 + rep)).unwrap();
                    assert!(in_law(&l, &row), "{name}: {} backend sampled outside the law of lines {red:?}", s.backend_name());
                }
            }
        }
        let a = s.sample_stats(3000, seed, 1).unwrap();
        let b = s.sample_stats(3000, seed, 3).unwrap();
        assert_eq!(a, b, "{name}: {} sampling depends on the thread count", s.backend_name());
        let out = s.sample(3000, seed, 2).unwrap();
        let ones: u64 = out.dets.iter().map(|x| x.count_ones() as u64).sum();
        assert_eq!(ones, a.det_ones, "{name}: sample() and sample_stats() disagree");
        hashes.push(a.hash);
    }
    assert_eq!(hashes[0], hashes[1], "{name}: bitsliced and sparse composition disagree on identical randomness");
    let live = (0..m).filter(|&i| v3.line_p[i] > 0.0).count();
    if dist && live <= 12 && d + o <= 16 {
        let exact = exact_distribution(v3);
        let shots = 120_000usize;
        for backend in [Backend::Flat, Backend::Bitsliced, Backend::Sparse, Backend::Auto] {
            let mut s = SamplerV3::new(v3, backend).unwrap_or_else(|e| panic!("{name}: {backend:?}: {e}"));
            let out = s.sample(shots, seed ^ 0xD157, 2).unwrap();
            let mut counts: HashMap<u64, u64> = HashMap::new();
            for sh in 0..shots {
                let x = outcome_of(
                    &out.dets[sh * out.det_bytes..(sh + 1) * out.det_bytes],
                    &out.obs[sh * out.obs_bytes..(sh + 1) * out.obs_bytes],
                    d,
                    o,
                );
                *counts.entry(x).or_insert(0) += 1;
            }
            for (x, c) in &counts {
                assert!(exact.contains_key(x), "{name}: {} backend produced impossible outcome {x:#b} ({c} times)", s.backend_name());
            }
            for (x, &p) in &exact {
                let c = counts.get(x).copied().unwrap_or(0) as f64;
                let tol = 6.5 * (p * (1.0 - p) / shots as f64).sqrt() + 10.0 / shots as f64;
                assert!(
                    (c / shots as f64 - p).abs() <= tol,
                    "{name}: {} backend frequency of outcome {x:#b} is {} but the exact probability is {p}",
                    s.backend_name(),
                    c / shots as f64
                );
            }
        }
    }
}

/// Two exponent lists describe the same operator modulo a scalar phase: they differ only by
/// `e = 2` on a set of axes whose Pauli product is the identity (zero image, gauge and hidden).
fn eta_equal_mod_scalar(v3: &FactoredXdem, a: &[(u32, u8)], b: &[(u32, u8)]) -> bool {
    let mut diff: HashMap<u32, u8> = HashMap::new();
    for &(x, e) in a {
        *diff.entry(x).or_insert(0) += e;
    }
    for &(x, e) in b {
        *diff.entry(x).or_insert(0) += 4 - e;
    }
    let ax = v3.resolve_axes();
    let (mut img, mut g, mut h) = (Vec::new(), Vec::new(), Vec::new());
    for (&x, &e) in &diff {
        match e & 3 {
            0 => {}
            2 => {
                img.extend_from_slice(ax.img.row(x as usize));
                g.extend_from_slice(ax.g.row(x as usize));
                h.extend_from_slice(ax.h.row(x as usize));
            }
            _ => return false,
        }
    }
    xor_reduce(&mut img);
    xor_reduce(&mut g);
    xor_reduce(&mut h);
    img.is_empty() && g.is_empty() && h.is_empty()
}

struct ShotSet {
    truth: Vec<Vec<u32>>,
    hyp: Vec<Vec<u32>>,
    dets: Vec<Vec<u64>>,
}

struct V3Eval {
    r2b: bool,
    /// Per correction (None, R2b, Optimal): (score, action, c).
    out: [Vec<(f64, LinesAction, Vec<u8>)>; 3],
}

fn v3_eval(v3: &FactoredXdem, set: &ShotSet) -> V3Eval {
    let mut sc = ScorerV3::new(v3);
    let r2b = v3.r2b_available().0;
    let mut out: [Vec<(f64, LinesAction, Vec<u8>)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (ci, corr) in [Correction::None, Correction::R2b, Correction::Optimal].into_iter().enumerate() {
        if corr == Correction::R2b && !r2b {
            continue;
        }
        for s in 0..set.truth.len() {
            let x = sc.score(&set.truth[s], &set.hyp[s], &set.dets[s], corr).unwrap_or_else(|e| {
                panic!("v3 score failed ({corr:?}, truth {:?}, hyp {:?}): {e}", set.truth[s], set.hyp[s])
            });
            out[ci].push((x.score, x.action, x.c));
        }
    }
    V3Eval { r2b, out }
}

struct LegacyEval {
    r2b: bool,
    out: [Vec<(f64, LinesAction, Vec<u8>)>; 3],
    k: Vec<Vec<xtim_rs::KObs>>,
    r2b_corr: Option<xtim_rs::CorrectionOut>,
}

fn legacy_eval(file: &xtim_rs::XdemFile, truth: &[Vec<i32>], hyp: &[Vec<i32>], dets: &[Vec<u64>]) -> LegacyEval {
    let (d, o) = (file.d, file.o);
    let shots = truth.len();
    let nb = (d + 7) / 8;
    let wd = (d + 63) / 64;
    let mut ls = XdemSampler::new(file.clone(), DEFAULT_CACHE_CAP).expect("legacy scorer");
    let r2b = ls.r2b_available().0;
    let mut dets8 = vec![0u8; shots * nb];
    let (mut foff, mut fids, mut hoff, mut hids) = (vec![0i64], Vec::<i32>::new(), vec![0i64], Vec::<i32>::new());
    for s in 0..shots {
        for j in 0..d {
            if bit(&dets[s], j) {
                dets8[s * nb + (j >> 3)] |= 1 << (j & 7);
            }
        }
        fids.extend_from_slice(&truth[s]);
        foff.push(fids.len() as i64);
        hids.extend_from_slice(&hyp[s]);
        hoff.push(hids.len() as i64);
    }
    let mut out: [Vec<(f64, LinesAction, Vec<u8>)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (ci, corr) in [Correction::None, Correction::R2b, Correction::Optimal].into_iter().enumerate() {
        if corr == Correction::R2b && !r2b {
            continue;
        }
        let mut sc = vec![0f64; shots];
        let mut act = vec![LinesAction::None; shots];
        let mut cb = vec![0u8; shots * o];
        ls.score_lines(shots, &dets8, &foff, &fids, &hoff, &hids, corr, &mut sc, Some(&mut act), Some(&mut cb))
            .unwrap_or_else(|e| panic!("legacy score_lines({corr:?}): {e}"));
        for s in 0..shots {
            out[ci].push((sc[s], act[s], cb[s * o..(s + 1) * o].to_vec()));
        }
    }
    let mut k = Vec::new();
    for s in 0..shots {
        let mut sw = dets[s].clone();
        sw.resize(wd + 1, 0);
        k.push(ls.k_optimal(&hyp[s], &sw).expect("legacy k_optimal"));
    }
    let r2b_corr = r2b.then(|| ls.correction(shots, &dets8, &hoff, &hids, Correction::R2b).expect("legacy correction"));
    LegacyEval { r2b, out, k, r2b_corr }
}

/// Differential of the factored scorer against the legacy scorer run on `lower_to_v1()`: the two
/// share one representation, so every score, `c` bit, optimal row and exported correction must
/// coincide (on every circuit class, including overlapping `CCZ`).
fn score_vs_lowered(name: &str, v3: &FactoredXdem, set: &ShotSet, strict_actions: bool) -> V3Eval {
    let low = lower::lower_to_v1(v3).expect("lower_to_v1").file;
    let conv = |x: &Vec<Vec<u32>>| -> Vec<Vec<i32>> { x.iter().map(|v| v.iter().map(|&i| i as i32).collect()).collect() };
    let le = legacy_eval(&low, &conv(&set.truth), &conv(&set.hyp), &set.dets);
    let me = v3_eval(v3, set);
    if me.r2b {
        assert!(le.r2b, "{name}: v3 advertises R2b but the lowered legacy model does not");
    }
    let mut sc = ScorerV3::new(v3);
    for (ci, cname) in ["None", "R2b", "Optimal"].iter().enumerate() {
        if ci == 1 && !(me.r2b && le.r2b) {
            continue;
        }
        for s in 0..set.truth.len() {
            let (a, b) = (&le.out[ci][s], &me.out[ci][s]);
            let ctx = || format!("{name}: {cname} shot {s} truth {:?} hyp {:?} dets {:?}", set.truth[s], set.hyp[s], set.dets[s]);
            assert!((a.0 - b.0).abs() < 1e-12, "{}: lowered-legacy score {} vs v3 {}", ctx(), a.0, b.0);
            if ci < 2 {
                assert_eq!(a.2, b.2, "{}: c bits differ", ctx());
                if strict_actions {
                    assert_eq!(a.1, b.1, "{}: action differs", ctx());
                }
            } else {
                let mk = sc.k_optimal(&set.hyp[s], &set.dets[s]).unwrap();
                for k in 0..v3.o {
                    let (x, y) = (&le.k[s][k], &mk[k]);
                    assert_eq!(x.frame, b.2[k], "{}: optimal frame of observable {k}", ctx());
                    assert_eq!(x.frame, y.frame, "{}: k_optimal frame of observable {k}", ctx());
                    assert_eq!((x.lossy, x.y), (y.lossy, y.y), "{}: optimal row of observable {k}", ctx());
                    assert_eq!(x.p.iter().map(|&v| v as u32).collect::<Vec<_>>(), y.p, "{}: pivots of observable {k}", ctx());
                    assert_eq!(x.s.iter().map(|&v| v as u32).collect::<Vec<_>>(), y.s, "{}: S_k of observable {k}", ctx());
                }
            }
        }
    }
    // Exported R2b correction K(H): eta_K,compat and strict-sign late tau.
    if let (true, Some(rc)) = (me.r2b, &le.r2b_corr) {
        for s in 0..set.truth.len() {
            let mine = sc.correction_r2b(&set.hyp[s]).unwrap();
            let (lo, hi) = (rc.late_off[s] as usize, rc.late_off[s + 1] as usize);
            let leg_eta: Vec<(u32, u8)> =
                (lo..hi).map(|x| (rc.late_axis[x] as u32, (rc.late_eta[x] as i32).rem_euclid(4) as u8)).collect();
            let (lo, hi) = (rc.tau_off[s] as usize, rc.tau_off[s + 1] as usize);
            let leg_tau: Vec<u32> = rc.tau_axis[lo..hi].iter().map(|&x| x as u32).collect();
            assert_eq!(leg_tau, mine.tau, "{name}: late_tau export differs for hyp {:?}", set.hyp[s]);
            // The legacy export leaves the exponent list empty on its rotation-free fast path.
            if !leg_eta.is_empty() || mine.eta.iter().any(|x| x.1 & 1 != 0) {
                assert!(
                    eta_equal_mod_scalar(v3, &leg_eta, &mine.eta),
                    "{name}: eta_K export differs for hyp {:?}: lowered-legacy {leg_eta:?} vs v3 {:?}",
                    set.hyp[s],
                    mine.eta
                );
                if strict_actions {
                    assert_eq!(leg_eta, mine.eta, "{name}: eta_K export differs literally for hyp {:?}", set.hyp[s]);
                }
            }
        }
    }
    me
}

fn random_line_shots(v3: &FactoredXdem, count: usize, seed: u64) -> ShotSet {
    let m = v3.num_lines();
    let wd = ((v3.d + 63) / 64).max(1);
    let sampler = SamplerV3::new(v3, Backend::Sparse).unwrap();
    let mut r = Rng(seed ^ 0x5C0E);
    let mut set = ShotSet { truth: Vec::new(), hyp: Vec::new(), dets: Vec::new() };
    for s in 0..count {
        let mut t: Vec<u32> = Vec::new();
        let mut h: Vec<u32>;
        if m > 0 {
            for _ in 0..r.below(5) {
                t.push(r.below(m) as u32);
            }
            h = t.clone();
            match r.below(4) {
                0 => {}
                1 => {
                    h.pop();
                    h.push(r.below(m) as u32);
                }
                2 => {
                    h.clear();
                    for _ in 0..r.below(4) {
                        h.push(r.below(m) as u32);
                    }
                }
                _ => h.push(r.below(m) as u32),
            }
        } else {
            h = Vec::new();
        }
        xor_reduce(&mut t);
        xor_reduce(&mut h);
        let row = sampler.sample_fired(&t, seed.wrapping_add(s as u64)).unwrap();
        let mut dw = vec![0u64; wd];
        for j in 0..v3.d {
            if bit(&row, j) {
                dw[j >> 6] |= 1u64 << (j & 63);
            }
        }
        // Occasionally leave the support.
        if v3.d > 0 && r.below(5) == 0 {
            let j = r.below(v3.d);
            dw[j >> 6] ^= 1u64 << (j & 63);
        }
        set.truth.push(t);
        set.hyp.push(h);
        set.dets.push(dw);
    }
    set
}

/// All `(truth, hyp, dets)` triples of a tiny model.
fn exhaustive_shots(v3: &FactoredXdem) -> ShotSet {
    let m = v3.num_lines();
    assert!(m <= 7 && v3.d <= 3);
    let mut set = ShotSet { truth: Vec::new(), hyp: Vec::new(), dets: Vec::new() };
    for t in 0u32..(1 << m) {
        for h in 0u32..(1 << m) {
            for dv in 0u64..(1 << v3.d) {
                set.truth.push((0..m as u32).filter(|&i| (t >> i) & 1 != 0).collect());
                set.hyp.push((0..m as u32).filter(|&i| (h >> i) & 1 != 0).collect());
                set.dets.push(vec![dv]);
            }
        }
    }
    set
}

/// Scoring differential against the legacy compiler's own model under the mechanism-to-line maps.
/// `exact`: non-overlapping circuit (scores, `c` bits and frames must coincide); otherwise only
/// the representation-independent `Optimal` scores are compared.
fn score_vs_legacy(name: &str, p: &Pair, count: usize, exact: bool, seed: u64) {
    let v3 = &p.v3;
    let nfl = p.faults.len();
    if nfl == 0 {
        return;
    }
    let wd = ((v3.d + 63) / 64).max(1);
    let sampler = SamplerV3::new(v3, Backend::Sparse).unwrap();
    let mut r = Rng(seed ^ 0x1E6A);
    let mut set = ShotSet { truth: Vec::new(), hyp: Vec::new(), dets: Vec::new() };
    let (mut lt, mut lh) = (Vec::new(), Vec::new());
    for s in 0..count {
        let mut tf: Vec<usize> = (0..r.below(5)).map(|_| r.below(nfl)).collect();
        let mut hf = tf.clone();
        match r.below(4) {
            0 => {}
            1 => {
                hf.pop();
                hf.push(r.below(nfl));
            }
            2 => hf = (0..r.below(4)).map(|_| r.below(nfl)).collect(),
            _ => hf.push(r.below(nfl)),
        }
        if s < nfl {
            // Every single fault as truth and hypothesis.
            tf = vec![s];
            hf = vec![s];
        }
        let split = |fs: &[usize]| -> (Vec<i32>, Vec<u32>) {
            let mut l: Vec<u32> = fs.iter().filter_map(|&x| p.faults[x].0.map(|v| v as u32)).collect();
            let mut m: Vec<u32> = fs.iter().filter_map(|&x| p.faults[x].1).collect();
            xor_reduce(&mut l);
            xor_reduce(&mut m);
            (l.into_iter().map(|x| x as i32).collect(), m)
        };
        let (tl, tm) = split(&tf);
        let (hl, hm) = split(&hf);
        let row = sampler.sample_fired(&tm, seed.wrapping_add(s as u64)).unwrap();
        let mut dw = vec![0u64; wd];
        for j in 0..v3.d {
            if bit(&row, j) {
                dw[j >> 6] |= 1u64 << (j & 63);
            }
        }
        if v3.d > 0 && r.below(6) == 0 {
            let j = r.below(v3.d);
            dw[j >> 6] ^= 1u64 << (j & 63);
        }
        set.truth.push(tm);
        set.hyp.push(hm);
        set.dets.push(dw);
        lt.push(tl);
        lh.push(hl);
    }
    let le = legacy_eval(&p.legacy, &lt, &lh, &set.dets);
    let me = v3_eval(v3, &set);
    for (ci, cname) in ["None", "R2b", "Optimal"].iter().enumerate() {
        if (ci == 1 && !(me.r2b && le.r2b)) || (!exact && ci < 2) {
            continue;
        }
        for s in 0..count {
            let (a, b) = (&le.out[ci][s], &me.out[ci][s]);
            let ctx = || format!("{name}: {cname} shot {s} v3 truth {:?} hyp {:?} legacy truth {:?} hyp {:?}", set.truth[s], set.hyp[s], lt[s], lh[s]);
            assert!((a.0 - b.0).abs() < 1e-12, "{}: legacy score {} vs v3 {}", ctx(), a.0, b.0);
            if exact {
                if ci < 2 {
                    assert_eq!(a.2, b.2, "{}: c bits differ", ctx());
                } else {
                    let fr: Vec<u8> = le.k[s].iter().map(|x| x.frame).collect();
                    assert_eq!(fr, b.2, "{}: optimal frames differ", ctx());
                }
            }
        }
    }
    if exact {
        assert_eq!(le.r2b, v3.r2b_predicates().0, "{name}: r2b availability differs from the legacy compiler");
    }
}

#[derive(Default, Debug)]
struct CausalReport {
    ok: usize,
    causal_errors: usize,
    rebuilds: u64,
}

/// Random noise plus out-of-order toggles (adding, removing, cancelling duplicates, touching
/// already revealed columns). Successful shots are audited against the exact law of the final
/// line set; refused toggles must be genuine causality violations.
fn check_causal(name: &str, v3: &FactoredXdem, rounds: usize, seed: u64) -> CausalReport {
    let model = CausalModelV3::new(v3.clone());
    let (n, m) = (v3.d + v3.o, v3.num_lines());
    let mut rep = CausalReport::default();
    if m == 0 || n == 0 {
        return rep;
    }
    let mut r = Rng(seed ^ 0xCA05A1);
    for round in 0..rounds {
        let mut present: Vec<u32> = (0..m as u32).filter(|_| r.below(m.max(4)) < 2).collect();
        let mut shot = model.shot(&present, seed.wrapping_add(round as u64));
        let mut cuts: Vec<usize> = (0..1 + r.below(4)).map(|_| r.below(n + 1)).collect();
        cuts.sort_unstable();
        let mut failed = false;
        let mut prev: Vec<u64> = Vec::new();
        let mut prev_len = 0usize;
        let mut step = |shot: &mut xtim_rs::xdem3::causal::CausalShotV3, present: &mut Vec<u32>, cut: Option<usize>, r: &mut Rng| -> bool {
            let tl: Vec<u32> = (0..r.below(3)).map(|_| r.below(m) as u32).collect();
            shot.fire_lines(&tl);
            present.extend_from_slice(&tl);
            xor_reduce(present);
            let res = match cut {
                Some(c) => shot.advance(c.max(shot.revealed_len())),
                None => shot.finish(),
            };
            match res {
                Ok(()) => {
                    // History is immutable.
                    for j in 0..prev_len {
                        assert_eq!(bit(&prev, j), shot.bit(j), "{name}: revealed bit {j} changed");
                    }
                    prev = shot.revealed().to_vec();
                    prev_len = shot.revealed_len();
                    true
                }
                Err(e) => {
                    // A refusal must be a real causality violation: the revealed prefix is no
                    // longer in the support of the new line set.
                    if n <= 64 {
                        let l = v3.law_ref(present).unwrap();
                        let row = prev.first().copied().unwrap_or(0);
                        assert!(!prefix_in_law(&l, row, prev_len), "{name}: toggle refused ({e}) although the revealed prefix is consistent with lines {present:?}");
                    }
                    false
                }
            }
        };
        for &c in &cuts {
            if !step(&mut shot, &mut present, Some(c), &mut r) {
                failed = true;
                break;
            }
        }
        if !failed && !step(&mut shot, &mut present, None, &mut r) {
            failed = true;
        }
        if failed {
            rep.causal_errors += 1;
            continue;
        }
        shot.check_against_law().unwrap_or_else(|e| panic!("{name}: causal shot fails the law audit: {e}"));
        assert_eq!(shot.present_lines(), present, "{name}: present line set");
        rep.ok += 1;
        rep.rebuilds += shot.rebuilds() as u64;
    }
    assert!(rep.ok > 0, "{name}: no causal shot completed");
    rep
}

/// Model-level harness (no circuit needed).
/// The bit-sliced bulk lowerer (chronological sweeps) and the single-line lowerer agree on every
/// line, in sweep order and under random access with changing `want_tau`.
fn check_bulk_lowerer(name: &str, v3: &FactoredXdem, seed: u64) {
    let m = v3.num_lines();
    let mut single = lower::Lowerer::new(v3);
    let mut bulk = lower::Lowerer::new_bulk(v3);
    let (mut a, mut b) = (lower::LineLow::default(), lower::LineLow::default());
    let mut rng = Rng(seed ^ 0xB01C);
    let mut cmp = |i: usize, tau: bool, bulk: &mut lower::Lowerer| {
        single.lower_line(i, tau, &mut a);
        bulk.lower_line(i, tau, &mut b);
        assert_eq!(
            (&a.rots, &a.early, &a.late, &a.tau),
            (&b.rots, &b.early, &b.late, &b.tau),
            "{name}: bulk lowering of line {i} (tau={tau}) differs"
        );
    };
    for i in 0..m.min(4000) {
        cmp(i, true, &mut bulk);
    }
    for _ in 0..m.min(400) {
        let i = rng.below(m);
        let tau = rng.below(2) == 1;
        cmp(i, tau, &mut bulk);
    }
}

fn model_check(name: &str, v3: &FactoredXdem, dist: bool, strict_actions: bool, seed: u64) -> CausalReport {
    validate::validate(v3, true, false).unwrap_or_else(|e| panic!("{name}: validate --flat: {e}"));
    check_bulk_lowerer(name, v3, seed);
    let avail = v3.r2b_available();
    assert_eq!(validate::validate(v3, true, true).is_ok(), avail.0, "{name}: r2b_available() and validate --r2b disagree ({})", avail.1);
    check_roundtrips(v3);
    check_lowering(v3, 260, 5, seed);
    check_predicates(v3);
    check_samplers(name, v3, dist, seed);
    let set = random_line_shots(v3, 300, seed);
    score_vs_lowered(name, v3, &set, strict_actions);
    let rep = check_causal(name, v3, 60, seed);
    // The same checks with the sparse elimination law forced in the sampler, in both gauge
    // coordinate layouts (hub tail / numbered by first use).
    for hub_max_bits in [elim::Tuning::default().hub_max_bits, 0] {
        elim::with_tuning(elim::Tuning { hub_max_bits, force_elim: true }, || {
            let tag = format!("{name}[elim,hub<={hub_max_bits}]");
            assert_eq!(SamplerV3::new(v3, Backend::Bitsliced).unwrap().law_name(), "sparse_elim", "{tag}");
            check_samplers(&tag, v3, dist, seed);
            score_vs_lowered(&tag, v3, &set, strict_actions);
            let r2 = check_causal(&tag, v3, 60, seed);
            assert_eq!(format!("{rep:?}"), format!("{r2:?}"), "{tag}: causal report depends on the layout");
        });
    }
    rep
}

#[derive(Clone, Copy)]
struct Opt {
    handles: bool,
    /// Non-overlapping circuit: legacy `None`/`R2b` scores and `c` bits must coincide.
    exact_legacy: bool,
    max_k: usize,
    dist: bool,
    strict_actions: bool,
}

const STD: Opt = Opt { handles: false, exact_legacy: true, max_k: 3, dist: true, strict_actions: true };

/// Full circuit-level harness.
fn full_check(name: &str, stim: &str, o: Opt) -> Pair {
    let p = compile_pair_opt(stim, o.handles);
    let n = p.faults.len();
    let subs = if n <= 26 { all_subsets(n, o.max_k) } else { random_subsets(n, 700, o.max_k + 2, 0xA11CE ^ n as u64) };
    check_laws(&p, &subs);
    let rep = model_check(name, &p.v3, o.dist, o.strict_actions, 0xFAB1E ^ n as u64);
    score_vs_legacy(name, &p, 400, o.exact_legacy, 0x5EED ^ n as u64);
    eprintln!(
        "{name}: D={} O={} r={} m={} A={} rots={} lines={} inputs={} tc={} rtc={} faults={n} subsets={} causal={rep:?}",
        p.v3.d,
        p.v3.o,
        p.v3.r,
        p.v3.m,
        p.v3.num_axes(),
        p.v3.num_rots(),
        p.v3.num_lines(),
        p.v3.num_inputs(),
        p.v3.tc,
        p.v3.rtc,
        subs.len()
    );
    p
}

fn model(text_: &str) -> FactoredXdem {
    let f = text::parse_str(text_).expect("hand-written model parses");
    validate::validate_load(&f).expect("hand-written model passes section 5.1");
    f
}

/// Lines (by id) whose singleton activates at least one rotation, per side of `rtc`.
fn activators(v3: &FactoredXdem) -> Vec<(bool, bool)> {
    let mut lw = lower::Lowerer::new(v3);
    let mut low = lower::LineLow::default();
    (0..v3.num_lines())
        .map(|i| {
            lw.lower_line(i, false, &mut low);
            (!low.early.is_empty(), !low.late.is_empty())
        })
        .collect()
}

// =================================================================================================
// The 25 adversarial cases
// =================================================================================================

fn masks(p0: f64) -> String {
    let mut s = String::new();
    for (i, m) in ["X0", "X1", "X2", "X0 X1", "X0 X2", "X1 X2", "X0 X1 X2"].iter().enumerate() {
        s.push_str(&format!("E({}) {m}\n", p0 + 0.001 * i as f64));
    }
    s
}

/// Case 1: all ordered pairs / triples of `CCZ` fault masks (4-term cocycle, operator equivalence
/// against the legacy 3-term form, `CCZ^2` cancellation).
#[test]
fn case01_ccz_fault_mask_pairs_and_triples() {
    let stim = format!(
        "RX 0 1\nR 2\nCX 1 2\n{}CCZ 0 1 2\n{}CCZ 0 1 2\n{}CCZ 0 1 2\nCCZ 0 1 2\nCX 1 2\nMX 0 1\nM 2\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]\n",
        masks(0.01),
        masks(0.02),
        masks(0.03)
    );
    // 21 faults: every pair and triple (1561 subsets) is compared at the law level.
    let p = full_check("case01", &stim, Opt { dist: false, ..STD });
    assert_eq!(p.faults.len(), 21);
    assert!(p.v3.num_axes() <= 7, "three commuting CCZ layers share at most the 7 phase-polynomial axes");
    // CCZ^2 with no fault in between: the two byproducts multiply to a Pauli, so no line rotates.
    let sq = "RX 0 1\nR 2\nCX 1 2\nX_ERROR(0.05) 0 1 2\nCCZ 0 1 2\nCCZ 0 1 2\nCX 1 2\nMX 0 1\nM 2\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]\n";
    let q = full_check("case01/ccz^2", sq, Opt { max_k: 3, ..STD });
    assert_eq!(q.v3.num_rotating(), 0, "CCZ^2 must not leave a rotating line");
    assert!(q.v3.rotatable_axes().is_empty());
    assert!((0..q.v3.num_lines()).all(|i| !q.v3.line_rotates(i)));
    // The surviving exponents are all even: every activated axis carries e = 2.
    for i in 0..q.v3.num_lines() as u32 {
        assert!(q.v3.compose_ref(&[i]).unwrap().eta.iter().all(|&e| e == 0 || e == 2));
    }
}

/// Case 2: `CCZ` with unreachable legs (`dim X_g = 1`): Option-A three-`rot` emission, `R2b`
/// availability and the exported `R2b` correction (masks `001` vs `011`, `T`/`CS` late `tau`).
#[test]
fn case02_rank_one_ccz_option_a() {
    for (label, fault) in [("001", "X_ERROR(0.1) 2"), ("011", "E(0.1) X1 X2")] {
        let stim = format!(
            "RX 0 1\nR 2\n{fault}\nCCZ 0 1 2\nZ_ERROR(0.07) 0 1\nMX 0 1\nM 2\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
        );
        let p = full_check(&format!("case02/{label}"), &stim, STD);
        assert_eq!(p.v3.num_rots(), 3, "rank-one CCZ must emit exactly the Option-A triple");
        assert_eq!(p.v3.num_axes(), 3);
        assert!(p.v3.r2b_available().0, "{:?}", p.v3.r2b_available());
        validate::validate(&p.v3, true, true).unwrap();
    }
    // Late T / CS with a pre-cut activator: nonzero strict-sign late tau in the R2b export.
    let stim = "RX 0 1 3 4 5\nR 2 6\nX_ERROR(0.1) 2\nT 3\nCS 4 5\nX_ERROR(0.08) 3 4\nZ_ERROR(0.05) 5\nX_ERROR(0.05) 6\nM 6\nDETECTOR rec[-1]\nCCZ 0 1 2\nT_DAG 3\nCS_DAG 4 5\nZ_ERROR(0.03) 0 3\nMX 0 1 3 4 5\nM 2\nOBSERVABLE_INCLUDE(0) rec[-6]\nOBSERVABLE_INCLUDE(1) rec[-5]\nOBSERVABLE_INCLUDE(2) rec[-4]\nOBSERVABLE_INCLUDE(3) rec[-3]\nOBSERVABLE_INCLUDE(4) rec[-2]\nOBSERVABLE_INCLUDE(5) rec[-1]\n";
    let p = full_check("case02/late", stim, STD);
    let v3 = &p.v3;
    assert!(v3.rtc < v3.num_rots(), "expected late rotations");
    assert!(v3.r2b_available().0, "{:?}", v3.r2b_available());
    let mut sc = ScorerV3::new(v3);
    let mut with_tau = 0;
    for i in 0..v3.tc as u32 {
        let k = sc.correction_r2b(&[i]).unwrap();
        assert!(k.tau.iter().all(|&a| v3.late_axes().contains(&(a as usize))));
        with_tau += usize::from(!k.tau.is_empty() && !k.eta.is_empty());
    }
    assert!(with_tau >= 2, "expected pre-cut T and CS lines with nonzero late tau (found {with_tau})");
}

/// Case 3: repeated deduplicated axes crossing `tc`, including `T; T` (`e = 2`) with an
/// intervening fault (chronological-order check of the `FlatDense` lowering).
#[test]
fn case03_repeated_axes_crossing_tc() {
    let stim = "RX 0\nR 1\nT 0\nX_ERROR(0.1) 0\nT 0\nX_ERROR(0.12) 0\nX_ERROR(0.1) 1\nM 1\nDETECTOR rec[-1]\nT 0\nX_ERROR(0.15) 0\nT 0\nZ_ERROR(0.05) 0\nMX 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n";
    let p = full_check("case03", stim, Opt { max_k: 5, ..STD });
    let v3 = &p.v3;
    assert_eq!(v3.num_axes(), 1, "all four T gates share one deduplicated axis");
    assert!(v3.rtc > 0 && v3.rtc < v3.num_rots(), "the axis must be rotated on both sides of rtc");
    let set = exhaustive_shots(v3);
    score_vs_lowered("case03/exhaustive", v3, &set, true);
    // Flat lowering: per-side e = 2 is folded into the flips, odd parts stay as rot / late.
    let low = lower::lower_to_v1(v3).unwrap().file;
    assert!(!low.rot.is_empty() && !low.late.is_empty());
    assert!(low.rot.iter().chain(&low.late).all(|r| r.e & 1 == 1), "lowered exponents must be odd");
}

/// Case 4: post-final-gate fault with zero readout image and nonzero reverse-frame sign.
#[test]
fn case04_post_final_gate_sign_only_fault() {
    let stim = "RX 0\nR 1\nT 0\nX_ERROR(0.1) 0\nT_DAG 0\nX_ERROR(0.2) 0\nX_ERROR(0.1) 1\nMX 0\nM 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]\n";
    let p = full_check("case04", stim, Opt { max_k: 3, ..STD });
    let v3 = &p.v3;
    // The X fault right before MX flips nothing but anticommutes with the rotated axis: it must
    // survive as its own line carrying only a backward strict-sign target.
    let sign_only: Vec<usize> = (0..v3.num_lines())
        .filter(|&i| v3.l_flip.row(i).is_empty() && v3.l_f.row(i).is_empty() && !v3.l_b.row(i).is_empty())
        .collect();
    assert_eq!(sign_only.len(), 1, "expected exactly one sign-only line:\n{}", v3.to_text());
    assert!((v3.line_p[sign_only[0]] - 0.2).abs() < 1e-12);
    let c = v3.compose_ref(&[sign_only[0] as u32]).unwrap();
    assert!(c.flips.is_empty() && c.eta.iter().all(|&e| e == 0) && c.tau.iter().any(|&t| t != 0));
    // Its tau changes Optimal scoring of the truth against a rotating hypothesis.
    let set = exhaustive_shots(v3);
    score_vs_lowered("case04/exhaustive", v3, &set, true);
}

/// Case 5: distinct axes with identical `(img, K)` and different `hidden` support.
#[test]
fn case05_axes_differing_only_in_hidden() {
    // CS on |+>|0>: the axes Z0 and Z0*Z3 share image and gauge support; Z3 stabilises the
    // readout state and only shows up as hidden syndrome.
    let stim = "RX 0\nR 3 1\nX_ERROR(0.1) 0\nX_ERROR(0.1) 3\nCS 0 3\nZ_ERROR(0.05) 0\nX_ERROR(0.05) 1\nMX 0\nM 3 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-3]\n";
    let p = full_check("case05", stim, Opt { max_k: 4, ..STD });
    let v3 = &p.v3;
    let ax = v3.resolve_axes();
    let mut found = false;
    for a in 0..v3.num_axes() {
        for b in a + 1..v3.num_axes() {
            if ax.img.row(a) == ax.img.row(b) && ax.g.row(a) == ax.g.row(b) && ax.h.row(a) != ax.h.row(b) {
                found = true;
            }
        }
    }
    assert!(found, "expected two axes with identical (img, K) and different hidden support:\n{}", v3.to_text());
    assert!(v3.m >= 1);
    let set = exhaustive_shots(v3);
    score_vs_lowered("case05/exhaustive", v3, &set, true);
}

/// Case 6: non-CSS circuit (`CH`, `H`, `S`/`S_DAG`, `Y`, `TPP`) with negative signs and noisy
/// measurement feedback.
#[test]
fn case06_non_css_signs_and_noisy_feedback() {
    let stim = "H 0\nT 0\nH 0\nS 0\nH 0\nH 1\nX_ERROR(0.04) 0 1\nZ_ERROR(0.04) 0\nY_ERROR(0.03) 0\nCH 1 0\nMX(0.02) 1\nDETECTOR rec[-1]\n\
R 2 3\nH 2\nS 2\nTPP Y2*Z3\nDEPOLARIZE1(0.03) 2 3\nY 3\nTPP_DAG Y2*Z3\nY 3\nS_DAG 2\nH 2\nM 2 3\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n\
RX 5\nR 6\nCX 5 6\nH 5\nT 5\nX_ERROR(0.05) 5\nT_DAG 5\nH 5\nMY(0.02) 6\nCZ rec[-1] 5\nMY 5\nOBSERVABLE_INCLUDE(0) rec[-1]\n";
    let p = full_check("case06", stim, Opt { max_k: 3, dist: false, ..STD });
    let v3 = &p.v3;
    assert!(v3.ax_sign.iter().any(|&s| s != 0) || v3.rot_neg.iter().any(|&s| s != 0), "expected negative signs:\n{}", v3.to_text());
    assert!(v3.num_rotating() > 0);
    // The readout flip of the feedback record is a fault line of its own.
    assert!(p.faults.iter().filter(|f| f.1.is_some()).count() >= 10);
}

/// Case 7: reconvergent XOR diamonds (3^k paths; coalesced propagation must stay linear).
#[test]
fn case07_reconvergent_xor_diamonds() {
    // a_{i+1} = (a_i ^ s) ^ (a_i ^ t) ^ a_i : three paths per level, 3^48 paths in total.
    let levels = 48usize;
    let mut defs = String::new();
    let mut a = 0usize; // F0 = a_0, F1 = s, F2 = t
    let mut next = 3usize;
    for _ in 0..levels {
        let (b, c, e, a2) = (next, next + 1, next + 2, next + 3);
        defs.push_str(&format!("F{b} = F{a} ^ F1\nF{c} = F{a} ^ F2\nF{e} = F{b} ^ F{c}\nF{a2} = F{a} ^ F{e}\n"));
        a = a2;
        next += 4;
    }
    let text_ = format!(
        "xdem 3 detectors 2 observables 1 gauge 1 hidden 0 tc 4 rtc 1 fwd {next} bwd 0\naxis Q0 img D0 L0 gauge g0 x F{a}\n{defs}rot +Q0 if F{a}\nerror(0.1) F0\nerror(0.2) D1 F1\nerror(0.15) L0 F2\nerror(0.05) D0 D1\n"
    );
    let t0 = std::time::Instant::now();
    let v3 = model(&text_);
    // a_k = a_0 ^ k (s ^ t): with an even number of levels only F0 activates the rotation.
    let act = activators(&v3);
    assert_eq!(act.iter().map(|x| x.0).collect::<Vec<_>>(), vec![true, false, false, false]);
    model_check("case07", &v3, true, true, 7);
    assert!(t0.elapsed().as_secs_f64() < 20.0, "diamond propagation is not linear");
    // The same shape from a real circuit: CX fan-out / fan-in around a T pair.
    let stim = "RX 0\nR 1 2 3\nX_ERROR(0.1) 1\nCX 1 2 1 3\nCX 2 0 3 0\nT 0\nCX 2 0\nX_ERROR(0.1) 0 2\nT_DAG 0\nCX 2 0 2 1 3 1\nCX 1 0\nMX 0\nM 1 2 3\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-4]\n";
    full_check("case07/circuit", stim, Opt { max_k: 3, ..STD });
}

const HANDLE_CCZ: &str = "RX 0 1\nR 2 3\nCX 1 2\nX_ERROR(0.25) 0 1 2\nCCZ 0 1 2\nZ_ERROR(0.25) 0\nX_ERROR(0.03) 0 1 2\nCCZ 0 1 2\nCX 1 2\nMX 0\nDETECTOR rec[-1]\nX_ERROR(0.25) 3\nZ_ERROR(0.04) 1\nMX 1\nDETECTOR rec[-1]\nM 2 3\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]\n";

/// Case 8: out-of-order `CausalShotV3` handle toggles, including removing an active line and
/// prefix rebuilds.
#[test]
fn case08_causal_out_of_order_toggles() {
    let p = full_check("case08", HANDLE_CCZ, Opt { handles: true, max_k: 4, ..STD });
    let v3 = &p.v3;
    assert_eq!(v3.num_inputs(), 5, "five HANDLE_P sites must become input records");
    assert!(v3.input_lines().iter().all(|&l| l == xtim_rs::xdem3::NONE || v3.line_p[l as usize] == 0.0));
    let rep = check_causal("case08/long", v3, 600, 0x8888);
    assert!(rep.rebuilds > 0, "out-of-order toggles never triggered a prefix rebuild: {rep:?}");
    assert!(rep.ok > 100, "{rep:?}");
    // Explicit handle API: fire, remove again, fire after the reveal.
    let model = CausalModelV3::new(v3.clone());
    let n = v3.d + v3.o;
    for seed in 0..40u64 {
        let mut shot = model.shot(&[], seed);
        shot.fire(&[0, 3]).unwrap();
        shot.fire(&[0]).unwrap(); // removes handle 0 again
        let mut want: Vec<u32> = vec![model.handles[3]];
        want.retain(|&l| l != xtim_rs::xdem3::NONE);
        assert_eq!(shot.present_lines(), want);
        shot.advance(1).unwrap();
        // Handle 4 (X on qubit 3) only affects the last detector: no rebuild needed.
        shot.fire(&[4]).unwrap();
        shot.advance(n).unwrap();
        assert_eq!(shot.rebuilds(), 0);
        shot.check_against_law().unwrap();
        assert!(shot.fire(&[99]).is_err(), "unknown handle id accepted");
    }
    // Restart reuses the shot.
    let mut shot = model.shot(&[], 1);
    for seed in 0..20u64 {
        let noise: Vec<u32> = (0..v3.num_lines() as u32).filter(|l| (seed >> (l % 5)) & 1 != 0).collect();
        shot.restart(&noise, seed);
        shot.finish().unwrap();
        shot.check_against_law().unwrap();
        assert_eq!(shot.present_lines(), noise);
    }
}

/// Case 9: open-port style certification with input-only rotatable axes and a channel whose
/// Walsh-Hadamard projected rank is smaller than its physical rank.
#[test]
fn case09_input_only_axes_and_projected_channels() {
    let stim = "RX 0\nR 1 2 3\nT 0\nX_ERROR(0.25) 0\nZ_ERROR(0.25) 0\nT_DAG 0\nDEPOLARIZE2(0.06) 1 2\nPAULI_CHANNEL_1(0.02, 0.03, 0.04) 3\nMX 0\nM 1 2 3\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-4]\n";
    let p = full_check("case09", stim, Opt { handles: true, max_k: 4, ..STD });
    let v3 = &p.v3;
    assert_eq!(v3.num_inputs(), 2);
    // Only input lines activate the rotation.
    let act = activators(v3);
    let inputs = v3.input_lines();
    assert!(!v3.rotatable_axes().is_empty());
    for (i, a) in act.iter().enumerate() {
        if a.0 || a.1 {
            assert!(inputs.contains(&(i as u32)), "line {i} activates a rotation but is not an input:\n{}", v3.to_text());
        }
    }
    assert!(act.iter().any(|a| a.0 || a.1));
    // DEPOLARIZE2 before Z-basis readout: 15 physical Paulis project onto 3 distinct mechanisms,
    // PAULI_CHANNEL_1 onto 1; probabilities must match the legacy projection line by line.
    let errors: Vec<usize> = (0..v3.num_lines()).filter(|&i| v3.line_p[i] > 0.0).collect();
    assert_eq!(errors.len(), 4, "projected mechanisms:\n{}", v3.to_text());
    for f in &p.faults {
        if let (Some(l), Some(m)) = (f.0, f.1) {
            assert!((p.legacy.p[l] - v3.line_p[m as usize]).abs() < 1e-12, "projected probability differs");
        }
    }
    // The legacy open-port pipeline (xdem 2) is retained unchanged for the same gadget.
    let spec = xtim_rs::open_port::OpenPortSpec::bare("X_ERROR(0.1) 0\nT 0\nX_ERROR(0.2) 0", "T 0", &[0]).unwrap();
    let f2 = xtim_rs::open_port::compile_open_port(&spec).unwrap();
    assert!(xtim_rs::open_port::emit_v2(&f2).starts_with("xdem 2 "));
}

/// Case 10: two-observable no-fold scoring counterexample.
#[test]
fn case10_two_observable_no_fold() {
    let stim = "RX 0 1\nR 2\nX_ERROR(0.1) 2\nT 1\nE(0.1) X0 X1\nM 2\nDETECTOR rec[-1]\nT 0 1\nT 0\nE(0.05) Z0\nE(0.07) Z1\nMY 0 1\nOBSERVABLE_INCLUDE(0) rec[-2]\nOBSERVABLE_INCLUDE(1) rec[-1]\n";
    let p = full_check("case10", stim, Opt { max_k: 4, ..STD });
    let v3 = &p.v3;
    assert_eq!((v3.o, v3.num_axes()), (2, 2));
    let set = exhaustive_shots(v3);
    let me = score_vs_lowered("case10/exhaustive", v3, &set, true);
    // And against the legacy compiler, exhaustively over the physical faults.
    score_vs_legacy("case10/legacy", &p, 600, true, 10);
    // The correlated fault rotates Q(obs 0) twice (a Pauli) and Q(obs 1) once: folding the even
    // part away per observable would change the R2b verdicts; both branches must occur.
    assert!(me.out[1].iter().any(|x| x.1 == LinesAction::Applied));
    assert!(me.out[1].iter().any(|x| x.1 != LinesAction::Applied));
}

/// Case 11: two distinct rank-one `CCZ` fault lines whose late product is `(2,2,2)` in the flat
/// lowering and empty in the factored form.
#[test]
fn case11_rank_one_lines_with_scalar_late_product() {
    let stim = "RX 0 1\nR 2 3\nX_ERROR(0.1) 2\nCX 2 3\nX_ERROR(0.12) 2\nM 3\nDETECTOR rec[-1]\nCCZ 0 1 2\nZ_ERROR(0.05) 0 1\nMX 0 1\nM 2\nOBSERVABLE_INCLUDE(0) rec[-3]\nOBSERVABLE_INCLUDE(1) rec[-2]\nOBSERVABLE_INCLUDE(2) rec[-1]\n";
    let p = full_check("case11", stim, Opt { max_k: 4, strict_actions: false, ..STD });
    let v3 = &p.v3;
    assert_eq!(v3.num_rots(), 3);
    assert_eq!(v3.rtc, 0, "the CCZ acts after the cut: all rotations are late");
    let act = activators(v3);
    let rot_lines: Vec<u32> = (0..v3.num_lines() as u32).filter(|&i| act[i as usize].1).collect();
    assert_eq!(rot_lines.len(), 2, "two distinct pre-cut lines activate the same Option-A triple");
    assert!(rot_lines.iter().all(|&l| (l as usize) < v3.tc));
    // Factored: the shared control is toggled twice, nothing rotates, K is empty.
    let c = v3.compose_ref(&rot_lines).unwrap();
    assert!(c.eta.iter().all(|&e| e == 0), "factored late product must be empty");
    let mut sc = ScorerV3::new(v3);
    assert!(sc.correction_r2b(&rot_lines).unwrap().eta.is_empty());
    for l in &rot_lines {
        assert_eq!(sc.correction_r2b(&[*l]).unwrap().eta.len(), 3);
    }
    // Flat: each lowered line carries three odd late exponents; their product is (2,2,2).
    let low = lower::lower_to_v1(v3).unwrap().file;
    for &l in &rot_lines {
        let l = l as usize;
        assert_eq!(low.late_off[l + 1] - low.late_off[l], 3);
    }
    let lc = compose(&low, &rot_lines.iter().map(|&x| x as i32).collect::<Vec<_>>()).unwrap();
    assert!(lc.eta.iter().all(|x| x.1 % 2 == 0), "flat product must be even: {:?}", lc.eta);
    let set = exhaustive_shots(v3);
    score_vs_lowered("case11/exhaustive", v3, &set, false);
}

/// Case 12: rank-two `CCZ` with 6 polynomial axes vs. 7 min-weight reachable axes.
#[test]
fn case12_rank_two_ccz_polynomial_axes() {
    let stim = "RX 0 2\nR 1 3\nE(0.1) X0 X1\nE(0.12) X1 X2\nCCZ 0 1 2\nZ_ERROR(0.05) 0 2\nX_ERROR(0.04) 3\nMX 0 2\nM 1 3\nDETECTOR rec[-4]\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-3]\nOBSERVABLE_INCLUDE(1) rec[-2]\n";
    let p = full_check("case12", stim, Opt { max_k: 4, ..STD });
    let v3 = &p.v3;
    assert!(v3.num_rots() <= 6, "dim-2 CCZ must use at most 6 rots (found {}):\n{}", v3.num_rots(), v3.to_text());
    assert!(v3.num_axes() <= 6);
    let used: std::collections::BTreeSet<u32> = v3.rot_axis.iter().copied().collect();
    assert_eq!(used.len(), v3.num_axes(), "every emitted axis is rotated");
}

/// Case 13: two identical `T` rotations on a shared control, within one side of `rtc` and split
/// across `rtc` (per-side `line_rotates`, cross-side folding).
#[test]
fn case13_identical_rotations_same_side_and_split() {
    // (a) same side: T; T -> e = 2 on one control, a Pauli; nothing rotates.
    let a = "RX 0\nR 1\nX_ERROR(0.1) 0\nT 0\nT 0\nS_DAG 0\nX_ERROR(0.1) 1\nZ_ERROR(0.05) 0\nMX 0\nM 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]\n";
    let pa = full_check("case13/same-side", a, Opt { max_k: 3, ..STD });
    assert_eq!(pa.v3.num_rots(), 2);
    assert_eq!((pa.v3.rot_axis[0], pa.v3.rot_ctrl[0], pa.v3.rot_neg[0]), (pa.v3.rot_axis[1], pa.v3.rot_ctrl[1], pa.v3.rot_neg[1]));
    assert_eq!(pa.v3.num_rotating(), 0);
    assert!((0..pa.v3.num_lines()).all(|i| !pa.v3.line_rotates(i)));
    // (b) split: T before the cut, T_DAG after it; the pair must not cancel across rtc.
    let b = "RX 0\nR 1\nX_ERROR(0.1) 0\nT 0\nX_ERROR(0.1) 1\nM 1\nDETECTOR rec[-1]\nT_DAG 0\nZ_ERROR(0.05) 0\nMX 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n";
    let pb = full_check("case13/split-cancel", b, Opt { max_k: 3, ..STD });
    assert_eq!((pb.v3.num_rots(), pb.v3.rtc), (2, 1), "one early and one late rot:\n{}", pb.v3.to_text());
    assert_eq!(pb.v3.rot_ctrl[0], pb.v3.rot_ctrl[1]);
    assert_ne!(pb.v3.rot_neg[0], pb.v3.rot_neg[1]);
    assert_eq!(pb.v3.num_rotating(), 1, "odd on each side: the line rotates");
    score_vs_lowered("case13/split-cancel/exhaustive", &pb.v3, &exhaustive_shots(&pb.v3), true);
    // (c) split: T before and T after (total S, undone by S_DAG): odd early, odd late.
    let c = "RX 0\nR 1\nX_ERROR(0.1) 0\nT 0\nX_ERROR(0.1) 1\nM 1\nDETECTOR rec[-1]\nT 0\nS_DAG 0\nZ_ERROR(0.05) 0\nMX 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n";
    let pc = full_check("case13/split-sum", c, Opt { max_k: 3, ..STD });
    assert_eq!((pc.v3.num_rots(), pc.v3.rtc), (2, 1));
    assert_eq!(pc.v3.rot_neg[0], pc.v3.rot_neg[1]);
    let act = activators(&pc.v3);
    assert!(act.iter().any(|x| x.0 && x.1));
    score_vs_lowered("case13/split-sum/exhaustive", &pc.v3, &exhaustive_shots(&pc.v3), true);
}

/// Case 14: corrupted `rot +Q0 if F0` with zero strict `x` and two distinct activators must fail
/// §5.2; a single activator passes; an Option-A rank-one triple passes.
#[test]
fn case14_two_activators_without_strict_sign() {
    let bad = "xdem 3 detectors 1 observables 1 gauge 1 hidden 0 tc 2 rtc 1 fwd 1 bwd 0\naxis Q0 img D0 gauge g0\nrot +Q0 if F0\nerror(0.1) F0\nerror(0.1) L0 F0\n";
    let f = model(bad);
    let e = validate::validate_flat(&f).expect_err("two activators without a strict sign must fail section 5.2");
    assert!(e.to_string().contains("5.2") || e.to_string().to_lowercase().contains("flat"), "unexpected message: {e}");
    assert!(validate::validate(&f, false, true).is_err());
    assert!(!f.r2b_available().0);
    assert!(SamplerV3::new(&f, Backend::Flat).is_err(), "FlatDense must refuse a non-lowerable model");
    assert!(lower::lower_to_v1(&f).is_err(), "lower_to_v1 must refuse a non-lowerable model");
    // Normative factored sampling is still well defined.
    let mut s = SamplerV3::new(&f, Backend::Auto).unwrap();
    assert_ne!(s.backend_name(), "flat");
    s.sample(2000, 1, 1).unwrap();
    // Single activator: passes.
    let good = "xdem 3 detectors 1 observables 1 gauge 1 hidden 0 tc 2 rtc 1 fwd 1 bwd 0\naxis Q0 img D0 gauge g0\nrot +Q0 if F0\nerror(0.1) F0\nerror(0.1) L0\n";
    let g = model(good);
    model_check("case14/single-activator", &g, true, true, 14);
    // Standard anchoring (x F0) with two activators: passes.
    let anchored = "xdem 3 detectors 1 observables 1 gauge 1 hidden 0 tc 2 rtc 1 fwd 1 bwd 0\naxis Q0 img D0 gauge g0 x F0\nrot +Q0 if F0\nerror(0.1) F0\nerror(0.1) L0 F0\n";
    model_check("case14/anchored", &model(anchored), true, true, 15);
    // Option-A triple on {Q0, Q1, Q0*Q1} with zero strict x and two activators: the disagreement
    // group cancels exactly (K and H sum to zero).
    let triple = "xdem 3 detectors 2 observables 1 gauge 2 hidden 0 tc 2 rtc 3 fwd 1 bwd 0\naxis Q0 img D0 gauge g0\naxis Q1 img D1 gauge g1\naxis Q2 img D0 D1 gauge g0 g1\nrot +Q0 if F0\nrot +Q1 if F0\nrot -Q2 if F0\nerror(0.1) F0\nerror(0.1) L0 F0\n";
    let t = model(triple);
    validate::validate_flat(&t).expect("Option-A triple must pass section 5.2");
    model_check("case14/option-a", &t, true, true, 16);
    // The compiler's own rank-one emission passes too.
    let stim = "RX 0 1\nR 2\nX_ERROR(0.1) 2\nH 2\nZ_ERROR(0.1) 2\nH 2\nCCZ 0 1 2\nMX 0 1\nM 2\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]\n";
    let c = compile_stim_to_xdem3(stim, CompileV3Options::default()).unwrap();
    validate::validate(&c.model, true, true).unwrap();
    // Breaking the triple (dropping one leg) is caught.
    let broken = triple.replace("rot -Q2 if F0\n", "").replace("rtc 3", "rtc 2");
    assert!(validate::validate_flat(&model(&broken)).is_err());
}

/// Case 15: early and late `rot` sharing one CSE `F` bit.
#[test]
fn case15_early_and_late_rot_share_control() {
    let stim = "RX 0 1\nR 2\nX_ERROR(0.1) 0\nZ_ERROR(0.05) 1\nCS 0 1\nX_ERROR(0.1) 2\nM 2\nDETECTOR rec[-1]\nCS_DAG 0 1\nZ_ERROR(0.05) 0 1\nMX 0 1\nOBSERVABLE_INCLUDE(0) rec[-2]\nOBSERVABLE_INCLUDE(1) rec[-1]\n";
    let p = full_check("case15", stim, Opt { max_k: 4, ..STD });
    let v3 = &p.v3;
    let early: std::collections::BTreeSet<u32> = v3.rot_ctrl[..v3.rtc].iter().copied().collect();
    let late: std::collections::BTreeSet<u32> = v3.rot_ctrl[v3.rtc..].iter().copied().collect();
    assert!(!early.is_empty() && !late.is_empty());
    assert!(early.intersection(&late).next().is_some(), "an F bit must control both an early and a late rot:\n{}", v3.to_text());
    score_vs_lowered("case15/exhaustive", v3, &exhaustive_shots(v3), true);
}

/// Case 16: open-port model with a logical `CCZ` ideal circuit: the factored core is purely
/// Clifford (rot-only), the ideal interface stays separate.
#[test]
fn case16_open_port_logical_ccz() {
    // Choi-state closure of the port: Bell pairs with references, input handles on the port,
    // noisy body, ideal inverse, Bell measurement.
    let body = "X_ERROR(0.05) 0 1 2\nCCZ 0 1 2\nX_ERROR(0.03) 0 1 2\n";
    let stim = format!(
        "RX 0 1 2\nR 3 4 5\nCX 0 3 1 4 2 5\nX_ERROR(0.25) 0 1 2\nZ_ERROR(0.25) 0 1 2\n{body}CCZ 0 1 2\nCX 0 3 1 4 2 5\nMX 0 1 2\nM 3 4 5\nDETECTOR rec[-6]\nDETECTOR rec[-5]\nDETECTOR rec[-4]\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
    );
    let p = full_check("case16", &stim, Opt { handles: true, max_k: 2, dist: false, ..STD });
    let v3 = &p.v3;
    assert_eq!(v3.num_inputs(), 6, "X and Z port handles on three qubits");
    assert!(v3.num_rots() > 0 && v3.num_axes() <= 7);
    // Input lines are never merged and carry p = 0.
    let inputs = v3.input_lines();
    assert!(inputs.iter().all(|&l| l != xtim_rs::xdem3::NONE && v3.line_p[l as usize] == 0.0));
    // Causal use: fire port Paulis as handles and audit the conditional law.
    let m = CausalModelV3::new(v3.clone());
    for seed in 0..60u64 {
        let mut shot = m.shot(&[], seed);
        let hs: Vec<u32> = (0..6u32).filter(|h| (seed >> h) & 1 != 0).collect();
        shot.fire(&hs).unwrap();
        shot.finish().unwrap();
        shot.check_against_law().unwrap();
    }
    // The legacy xdem 2 pipeline keeps the ideal logical CCZ in its separate interface object.
    let spec = xtim_rs::open_port::OpenPortSpec::bare(body, "CCZ 0 1 2", &[0, 1, 2]).unwrap();
    let f2 = xtim_rs::open_port::compile_open_port(&spec).unwrap();
    let t2 = xtim_rs::open_port::emit_v2(&f2);
    assert!(t2.starts_with("xdem 2 ") && t2.contains("ideal CCZ 0 1 2"));
    let back = xtim_rs::open_port::parse_v2(&t2).unwrap();
    assert_eq!(xtim_rs::open_port::emit_v2(&back), t2);
    // The xdem 3 text has no non-Clifford record kind at all.
    let t3 = v3.to_text();
    assert!(t3.lines().all(|l| ["xdem", "axis", "F", "B", "rot", "input", "error"].iter().any(|k| l.starts_with(k))));
}

/// Case 17: four-term causal handle touching an already revealed detector.
#[test]
fn case17_four_term_handle_after_reveal() {
    let c = compile_stim_to_xdem3(HANDLE_CCZ, CompileV3Options { handles: true, ..Default::default() }).unwrap();
    let v3 = c.model;
    assert!((0..v3.num_axes()).any(|a| v3.is_derived(a)), "rank-3 CCZ must use derived (4-term) axes:\n{}", v3.to_text());
    let m = CausalModelV3::new(v3.clone());
    let early = m.earliest_cols(&m.handles);
    // Handles 0..2 are the X faults in front of the first CCZ; structurally they reach detector 0.
    let (mut ok, mut refused, mut rebuilt) = (0, 0, 0u32);
    for seed in 0..400u64 {
        let h = (seed % 3) as u32;
        assert_eq!(early[h as usize], 0, "handle {h} must reach the first detector");
        let noise: Vec<u32> = (0..v3.num_lines() as u32).filter(|&l| v3.line_p[l as usize] > 0.0 && (seed >> (l % 7)) & 1 != 0).collect();
        let mut shot = m.shot(&noise, seed);
        shot.advance(1).unwrap();
        let before = shot.bit(0);
        shot.fire(&[h]).unwrap();
        let mut present = noise.clone();
        present.push(m.handles[h as usize]);
        xor_reduce(&mut present);
        match shot.finish() {
            Ok(()) => {
                assert_eq!(shot.bit(0), before, "revealed detector changed");
                shot.check_against_law().unwrap();
                if noise.is_empty() {
                    // Four e = 2 terms on axes containing detector 0: the prefix must be re-derived.
                    assert_eq!(shot.rebuilds(), 1, "late handle {h} must force exactly one prefix rebuild");
                }
                rebuilt += shot.rebuilds();
                ok += 1;
            }
            Err(_) => {
                let l = v3.law_ref(&present).unwrap();
                assert!(!prefix_in_law(&l, u64::from(before), 1), "consistent late handle was refused");
                refused += 1;
            }
        }
    }
    eprintln!("case17: ok={ok} refused={refused} rebuilds={rebuilt}");
    assert!(ok > 0 && rebuilt > 0, "no late handle was ever accepted with a rebuild");
    // Handle 3 (Z on qubit 0 between the CCZs) flips detector 0 outright. Fired after a
    // deterministic reveal it is a causality violation; when the detector was a fair coin under
    // the noise, conditioning on the revealed value is fine.
    assert_eq!(early[3], 0);
    let mut shot = m.shot(&[], 5);
    shot.advance(1).unwrap();
    assert!(!shot.bit(0));
    shot.fire(&[3]).unwrap();
    let e = shot.finish().expect_err("deterministic revealed detector flipped by a late handle");
    assert!(e.to_string().contains("already revealed"), "{e}");
    // In causal order the same handle is fine.
    let mut shot = m.shot(&[], 5);
    shot.fire(&[3]).unwrap();
    shot.finish().unwrap();
    assert!(shot.bit(0) && shot.rebuilds() == 0);
    shot.check_against_law().unwrap();
    // Noise line "X on qubit 1 between the CCZs" randomises detector 0: the late handle is accepted.
    let x1 = (0..v3.num_lines() as u32)
        .find(|&l| v3.line_p[l as usize] > 0.0 && {
            let law = v3.law_ref(&[l]).unwrap();
            law.coins.iter().any(|c| c.w[0] & 1 != 0)
        })
        .expect("a noise line that randomises detector 0");
    let mut accepted = 0;
    for seed in 0..30u64 {
        let mut shot = m.shot(&[x1], seed);
        shot.advance(1).unwrap();
        let before = shot.bit(0);
        shot.fire(&[3]).unwrap();
        shot.finish().unwrap();
        assert_eq!(shot.bit(0), before);
        assert_eq!(shot.rebuilds(), 1);
        shot.check_against_law().unwrap();
        accepted += 1;
    }
    assert_eq!(accepted, 30);
}

/// Case 18: `CCZ` plus an overlapping ordinary `T` rotation on a shared axis (`p`, `p + u`
/// counterexample): uncorrected equivalence with `XdemFile` holds, canonical normalisation is
/// internally consistent, fallback flips are allowed to differ from the legacy 3-term form.
#[test]
fn case18_ccz_overlapping_ordinary_t() {
    let stim = "R 0 1\nRX 2\nR 3\nX_ERROR(0.1) 0 1\nT 0\nCCZ 0 1 2\nT 1\nZ_ERROR(0.05) 2\nX_ERROR(0.04) 3\nMX 2\nM 0 1 3\nDETECTOR rec[-4]\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-3]\nOBSERVABLE_INCLUDE(1) rec[-2]\n";
    // exact_legacy = false: only law equivalence and Optimal scores are compared with XdemFile;
    // None / R2b are compared against the lowered model (same representation).
    let p = full_check("case18", stim, Opt { max_k: 4, ..STD });
    let v3 = &p.v3;
    assert!(v3.num_rots() >= 4);
    score_vs_lowered("case18/exhaustive", v3, &exhaustive_shots(v3), true);
    // Documented difference: count hypotheses whose fallback flips differ from the legacy model.
    let mut sc = ScorerV3::new(v3);
    let mut differing = 0;
    for s in all_subsets(p.faults.len(), 2) {
        let mut l: Vec<u32> = s.iter().filter_map(|&x| p.faults[x].0.map(|v| v as u32)).collect();
        let mut m: Vec<u32> = s.iter().filter_map(|&x| p.faults[x].1).collect();
        xor_reduce(&mut l);
        xor_reduce(&mut m);
        let mine = sc.compat_obs(&m).unwrap();
        let mut leg = vec![0u8; v3.o];
        for &i in &l {
            let i = i as usize;
            for &c in &p.legacy.flip_cols[p.legacy.flip_off[i] as usize..p.legacy.flip_off[i + 1] as usize] {
                if c as usize >= v3.d {
                    leg[c as usize - v3.d] ^= 1;
                }
            }
        }
        differing += usize::from(mine != leg);
    }
    eprintln!("case18: hypotheses with a fallback-flip difference vs the legacy 3-term form: {differing}");
    // The documented difference shows up on overlapping lattice-surgery circuits: wherever the
    // None-correction `c` bits or scores differ from the legacy model, the legacy fallback flips
    // differ from f_H^compat, while uncorrected laws (checked in the corpus law test) and Optimal
    // scores (checked in `score_vs_legacy`) agree.
    let Some(stim) = read_corpus_circuit("surgery_d3") else {
        eprintln!("corpus circuit surgery_d3 not available; skipping the documented-difference check");
        return;
    };
    let p = compile_pair(&stim);
    let v3 = &p.v3;
    let nfl = p.faults.len();
    let mut r = Rng(0x18);
    let sampler = SamplerV3::new(v3, Backend::Sparse).unwrap();
    let mut set = ShotSet { truth: Vec::new(), hyp: Vec::new(), dets: Vec::new() };
    let (mut lt, mut lh) = (Vec::new(), Vec::new());
    for s in 0..1500u64 {
        let tf: Vec<usize> = (0..1 + r.below(3)).map(|_| r.below(nfl)).collect();
        let mut hf = tf.clone();
        if r.below(2) == 0 {
            hf.push(r.below(nfl));
        }
        let split = |fs: &[usize]| -> (Vec<i32>, Vec<u32>) {
            let mut l: Vec<u32> = fs.iter().filter_map(|&x| p.faults[x].0.map(|v| v as u32)).collect();
            let mut m: Vec<u32> = fs.iter().filter_map(|&x| p.faults[x].1).collect();
            xor_reduce(&mut l);
            xor_reduce(&mut m);
            (l.into_iter().map(|x| x as i32).collect(), m)
        };
        let (tl, tm) = split(&tf);
        let (hl, hm) = split(&hf);
        let row = sampler.sample_fired(&tm, s).unwrap();
        let wd = (v3.d + 63) / 64;
        let mut dw = row[..wd].to_vec();
        if v3.d & 63 != 0 {
            dw[wd - 1] &= (1u64 << (v3.d & 63)) - 1;
        }
        set.truth.push(tm);
        set.hyp.push(hm);
        set.dets.push(dw);
        lt.push(tl);
        lh.push(hl);
    }
    let le = legacy_eval(&p.legacy, &lt, &lh, &set.dets);
    let me = v3_eval(v3, &set);
    let mut sc = ScorerV3::new(v3);
    let (mut differing, mut total) = (0usize, 0usize);
    for s in 0..set.truth.len() {
        let mine = sc.compat_obs(&set.hyp[s]).unwrap();
        let mut leg = vec![0u8; v3.o];
        for &i in &lh[s] {
            let i = i as usize;
            for &c in &p.legacy.flip_cols[p.legacy.flip_off[i] as usize..p.legacy.flip_off[i + 1] as usize] {
                if c as usize >= v3.d {
                    leg[c as usize - v3.d] ^= 1;
                }
            }
        }
        let fb_differs = mine != leg;
        let (a, b) = (&le.out[0][s], &me.out[0][s]);
        if a.2 != b.2 || (a.0 - b.0).abs() > 1e-12 {
            total += 1;
            assert!(fb_differs, "surgery_d3 shot {s}: None scoring differs from the legacy model although the fallback flips agree");
            differing += 1;
        }
        // Optimal scores are representation independent.
        assert!((le.out[2][s].0 - me.out[2][s].0).abs() < 1e-12, "surgery_d3 shot {s}: Optimal score differs");
    }
    eprintln!("case18: surgery_d3 None-scoring differences {total}, all {differing} explained by fallback flips");
    assert!(total > 0, "surgery_d3 is expected to exhibit the documented overlapping-CCZ fallback difference");
}

/// Case 19: late duplicate `T; T` pair with a pre-cut hypothesis and a nondeterministic law
/// (`B_H^>` offset and the complete `c` fallback rule across every decision branch).
#[test]
fn case19_late_duplicate_t_pair() {
    // Pre-cut X on qubit 0 crosses the late T; T pair (late e = 2: a folded Pauli B_H^>);
    // pre-cut X on qubit 2 activates the single late T_DAG (odd: nondeterministic law).
    let stim = "RX 0 2\nR 1\nT 2\nX_ERROR(0.1) 0\nX_ERROR(0.12) 2\nZ_ERROR(0.06) 0\nX_ERROR(0.1) 1\nM 1\nDETECTOR rec[-1]\nT 0\nT 0\nS_DAG 0\nT_DAG 2\nZ_ERROR(0.05) 0 2\nMX 0 2\nOBSERVABLE_INCLUDE(0) rec[-2]\nOBSERVABLE_INCLUDE(1) rec[-1]\n";
    let p = full_check("case19", stim, Opt { max_k: 5, ..STD });
    let v3 = &p.v3;
    assert!(v3.r2b_available().0, "{:?}", v3.r2b_available());
    assert_eq!(v3.rtc, 0, "all rotations are late");
    let set = exhaustive_shots(v3);
    let me = score_vs_lowered("case19/exhaustive", v3, &set, true);
    score_vs_legacy("case19/legacy", &p, 800, true, 19);
    // The pre-cut X on qubit 0 crosses both late T gates: eta^> = 2 plus the folded 2 b_H^> = 0.
    let mut sc = ScorerV3::new(v3);
    let act = activators(v3);
    let mut empty_k = 0;
    let mut odd_k = 0;
    for i in 0..v3.tc as u32 {
        let k = sc.correction_r2b(&[i]).unwrap();
        if act[i as usize].1 || !v3.l_f.row(i as usize).is_empty() {
            if k.eta.is_empty() {
                empty_k += 1;
            } else {
                odd_k += 1;
            }
        }
    }
    assert!(empty_k >= 1 && odd_k >= 1, "expected an empty-K and a nonempty-K pre-cut line ({empty_k}, {odd_k})");
    // Every decision branch occurs in the exhaustive sweep.
    let r2b = &me.out[1];
    let count = |a: LinesAction, pos: bool| r2b.iter().filter(|x| x.1 == a && (x.0 > 0.0) == pos).count();
    eprintln!(
        "case19 branches (positive / zero score): None {}/{}, Applied {}/{}, Withheld {}/{}",
        count(LinesAction::None, true),
        count(LinesAction::None, false),
        count(LinesAction::Applied, true),
        count(LinesAction::Applied, false),
        count(LinesAction::Withheld, true),
        count(LinesAction::Withheld, false)
    );
    for a in [LinesAction::None, LinesAction::Applied] {
        assert!(count(a, true) > 0 && count(a, false) > 0, "branch {a:?} is not exercised with both verdicts");
    }
    assert!(r2b.iter().any(|x| x.0 > 0.0 && x.0 < 1.0), "nondeterministic law expected");
}

/// Case 20: cross-`rtc` disagreement cancellation must be rejected by the partitioned §5.2 check.
#[test]
fn case20_cross_rtc_cancellation_rejected() {
    // One early and one late copy of the same non-standard rotation: summed across rtc the
    // disagreement vanishes (2 e_0 = 0), per side it does not.
    let bad = "xdem 3 detectors 1 observables 1 gauge 1 hidden 0 tc 2 rtc 1 fwd 1 bwd 0\naxis Q0 img D0 gauge g0\nrot +Q0 if F0\nrot +Q0 if F0\nerror(0.1) F0\nerror(0.1) L0 F0\n";
    let f = model(bad);
    assert!(validate::validate_flat(&f).is_err(), "cross-rtc cancellation accepted");
    assert!(!f.r2b_available().0);
    // Scalar group split across rtc: Q0, Q1 early and Q0*Q1 late.
    let split = "xdem 3 detectors 2 observables 1 gauge 2 hidden 0 tc 2 rtc 2 fwd 1 bwd 0\naxis Q0 img D0 gauge g0\naxis Q1 img D1 gauge g1\naxis Q2 img D0 D1 gauge g0 g1\nrot +Q0 if F0\nrot +Q1 if F0\nrot -Q2 if F0\nerror(0.1) F0\nerror(0.1) L0 F0\n";
    assert!(validate::validate_flat(&model(split)).is_err(), "cross-rtc scalar group accepted");
    // Both copies on one side: a per-side e = 2, which is fine.
    let ok = bad.replace("rtc 1", "rtc 2");
    model_check("case20/same-side", &model(&ok), true, true, 20);
    let ok = bad.replace("rtc 1", "rtc 0");
    model_check("case20/same-side-late", &model(&ok), true, true, 21);
}

/// Case 21: sign-only residual witness (`A_ir = 0`, `T_ia = 1` before a later activator) must be
/// rejected by the §5.2 residual fallback.
#[test]
fn case21_sign_only_residual_witness() {
    let bad = "xdem 3 detectors 1 observables 1 gauge 1 hidden 0 tc 2 rtc 1 fwd 2 bwd 0\naxis Q0 img D0 gauge g0 x F1\nrot +Q0 if F0\nerror(0.1) F1\nerror(0.1) L0 F0\n";
    let f = model(bad);
    assert!(validate::validate_flat(&f).is_err(), "sign-only residual witness accepted");
    // Same through the backward frame.
    let bad_b = "xdem 3 detectors 1 observables 1 gauge 1 hidden 0 tc 2 rtc 1 fwd 1 bwd 1\naxis Q0 img D0 gauge g0 x B0\nrot +Q0 if F0\nerror(0.1) B0\nerror(0.1) L0 F0\n";
    assert!(validate::validate_flat(&model(bad_b)).is_err(), "backward sign-only witness accepted");
    // Sign-only line AFTER the last activator: harmless.
    let ok = "xdem 3 detectors 1 observables 1 gauge 1 hidden 0 tc 2 rtc 1 fwd 1 bwd 1\naxis Q0 img D0 gauge g0 x F0 ^ B0\nrot +Q0 if F0\nerror(0.1) L0 F0\nerror(0.1) B0\n";
    model_check("case21/sign-after", &model(ok), true, true, 22);
    // Standard lines (A = T) in any order: fine.
    let ok2 = "xdem 3 detectors 1 observables 1 gauge 1 hidden 0 tc 2 rtc 1 fwd 1 bwd 0\naxis Q0 img D0 gauge g0 x F0\nrot +Q0 if F0\nerror(0.1) F0\nerror(0.1) L0 F0\n";
    model_check("case21/standard", &model(ok2), true, true, 23);
}

/// Case 22: derived late axis whose primitive parent has its last standalone occurrence early
/// (full `F ^ B` strict sign on pre-cut lines).
#[test]
fn case22_derived_late_axis_with_early_parent() {
    // Q2 = Q0 * Q1 is rotated late; Q0 is rotated standalone only early and is anchored there
    // (`x F0 ^ B0`). Line 2 anticommutes with Q0 after that anchor: it toggles the backward bit
    // B0 and, through F3, activates the late rotation of Q2. Its strict sign on Q2 is only right
    // when the parent's full F ^ B sign is used.
    let good = "xdem 3 detectors 1 observables 2 gauge 2 hidden 0 tc 4 rtc 1 fwd 5 bwd 1\n\
axis Q0 img L0 gauge g0 x F0 ^ B0\naxis Q1 img L1 gauge g1 x F1\naxis Q2 = Q0 ^ Q1\n\
F2 = F0 ^ F1\nF4 = F2 ^ F3\nrot +Q0 if F0\nrot +Q2 if F4\n\
error(0.1) D0 F0\nerror(0.12) F1\nerror(0.08) L0 F3 B0\nerror(0.1) D0 L1 F1\n";
    let f = model(good);
    assert!(f.is_derived(2) && f.rot_axis[1] == 2 && f.rtc == 1);
    assert_eq!(f.late_axes(), vec![2]);
    validate::validate(&f, true, true).expect("full F ^ B strict sign makes every line standard");
    model_check("case22/model", &f, true, true, 22);
    score_vs_lowered("case22/exhaustive", &f, &exhaustive_shots(&f), true);
    // tau_end of the derived axis is the XOR of its parents' full strict signs.
    for (line, want) in [(0u32, [1u8, 0, 1]), (1, [0, 1, 1]), (2, [1, 0, 1]), (3, [0, 1, 1])] {
        let c = f.compose_ref(&[line]).unwrap();
        assert_eq!(c.tau, want, "tau_end of line {line}");
    }
    // The R2b export carries the late tau of the pre-cut lines, including the B-only one.
    let mut sc = ScorerV3::new(&f);
    for line in 0..4u32 {
        let k = sc.correction_r2b(&[line]).unwrap();
        assert_eq!(k.tau, vec![2], "late tau of line {line}");
        assert_eq!(k.eta, vec![(2, 1)], "eta_K of line {line}");
    }
    // Dropping the backward toggle makes line 2 a sign disagreement in front of a later
    // activator: section 5.2 must reject it.
    let bad = good.replace("error(0.08) L0 F3 B0", "error(0.08) L0 F3");
    let g = model(&bad);
    assert!(validate::validate_flat(&g).is_err(), "missing parent B sign accepted");
    // Compiled analogue: a late rank-two CCZ whose derived axes share the parent of an early T.
    let stim = "R 0 1\nRX 2\nR 3\nX_ERROR(0.1) 0 1\nT 0\nZ_ERROR(0.05) 2\nX_ERROR(0.1) 3\nM 3\nDETECTOR rec[-1]\nX_ERROR(0.06) 0\nCCZ 0 1 2\nZ_ERROR(0.05) 2\nX_ERROR(0.03) 0 1\nMX 2\nM 0 1\nOBSERVABLE_INCLUDE(0) rec[-3]\nOBSERVABLE_INCLUDE(1) rec[-2]\nOBSERVABLE_INCLUDE(2) rec[-1]\n";
    let p = full_check("case22/circuit", stim, Opt { max_k: 4, ..STD });
    let v3 = &p.v3;
    let early_axes: std::collections::BTreeSet<u32> = v3.rot_axis[..v3.rtc].iter().copied().collect();
    let mut witness = false;
    for r in v3.rtc..v3.num_rots() {
        let a = v3.rot_axis[r] as usize;
        witness |= v3.is_derived(a) && v3.parents(a).iter().any(|p| early_axes.contains(p));
    }
    assert!(witness, "expected a derived late axis with an early-rotated parent:\n{}", v3.to_text());
    // Anchors of such parents combine a forward and a backward bit.
    assert!((0..v3.num_axes()).any(|a| !v3.is_derived(a) && v3.ax_xf[a] != xtim_rs::xdem3::NONE && v3.ax_xb[a] != xtim_rs::xdem3::NONE));
    let set = random_line_shots(v3, 1500, 22);
    score_vs_lowered("case22/more", v3, &set, true);
}

/// Case 23: dim-2 `CCZ` whose dropped constant-0 leg is weight one (last-occurrence anchoring
/// across derived-factor uses, late `tau`).
#[test]
fn case23_dim2_ccz_dropped_weight_one_leg() {
    let stim = "R 0 1\nRX 2\nR 3\nX_ERROR(0.1) 0 1\nX_ERROR(0.1) 3\nM 3\nDETECTOR rec[-1]\nCCZ 0 1 2\nZ_ERROR(0.05) 2\nX_ERROR(0.04) 0 1\nMX 2\nM 0 1\nOBSERVABLE_INCLUDE(0) rec[-3]\nOBSERVABLE_INCLUDE(1) rec[-2]\nOBSERVABLE_INCLUDE(2) rec[-1]\n";
    let p = full_check("case23", stim, Opt { max_k: 4, ..STD });
    let v3 = &p.v3;
    // X faults reach qubits 0 and 1 only: the Z2 leg is constant 0 and must be dropped.
    assert!(v3.num_rots() <= 6, "{}", v3.to_text());
    assert_eq!(v3.rtc, 0);
    let ax = v3.resolve_axes();
    for a in 0..v3.num_axes() {
        assert!(!(ax.img.row(a).is_empty() && ax.g.row(a).is_empty() && ax.h.row(a).is_empty()), "identity axis emitted");
    }
    let mut sc = ScorerV3::new(v3);
    let late = v3.late_axes();
    assert!(!late.is_empty());
    let mut tau_seen = false;
    for i in 0..v3.tc as u32 {
        let k = sc.correction_r2b(&[i]).unwrap();
        tau_seen |= !k.tau.is_empty();
    }
    assert!(tau_seen, "pre-cut activators must export a late tau");
    score_vs_lowered("case23/exhaustive", v3, &exhaustive_shots(v3), true);
}

/// Case 24: sparse XOR DAG encoding dense reachability: loading and validating must not
/// materialise the quadratic line-by-node reachability.
#[test]
fn case24_sparse_dag_dense_reachability() {
    let n = 30_000usize;
    let stride = 3_000usize;
    let naxes = n / stride;
    let mut t = String::with_capacity(n * 40);
    t.push_str(&format!(
        "xdem 3 detectors 64 observables 1 gauge {naxes} hidden 0 tc {n} rtc {naxes} fwd {} bwd 0\n",
        2 * n
    ));
    // Chain node c_i = F(2i+1) = c_{i-1} ^ s_i with s_i = F(2i): line i reaches every c_j, j >= i,
    // i.e. n^2 / 2 = 4.5e8 (line, node) pairs.
    for a in 0..naxes {
        let c = 2 * ((a + 1) * stride - 1) + 1;
        t.push_str(&format!("axis Q{a} img D{} gauge g{a} x F{c}\n", a % 64));
    }
    for i in 1..n {
        t.push_str(&format!("F{} = F{} ^ F{}\n", 2 * i + 1, 2 * i - 1, 2 * i));
    }
    // F1 is the chain head: a source toggled directly together with s_0.
    for a in 0..naxes {
        let c = 2 * ((a + 1) * stride - 1) + 1;
        t.push_str(&format!("rot +Q{a} if F{c}\n"));
    }
    for i in 0..n {
        if i == 0 {
            t.push_str("error(0.0001) D0 F1\n");
        } else {
            t.push_str(&format!("error(0.0001) D{} F{}\n", i % 64, 2 * i));
        }
    }
    let rss0 = xtim_rs::xdem3::peak_rss_mb();
    let t0 = std::time::Instant::now();
    let f = text::parse_str(&t).expect("parse");
    let t_parse = t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now();
    validate::validate_load(&f).expect("section 5.1");
    let t_load = t1.elapsed().as_secs_f64();
    let rss1 = xtim_rs::xdem3::peak_rss_mb();
    let t2 = std::time::Instant::now();
    validate::validate(&f, true, true).expect("sections 5.2 / 5.3");
    let t_full = t2.elapsed().as_secs_f64();
    let rss2 = xtim_rs::xdem3::peak_rss_mb();
    eprintln!("case24: n={n} parse {t_parse:.3}s, load-validate {t_load:.3}s (+{:.1} MB), --flat --r2b {t_full:.3}s (+{:.1} MB)", rss1 - rss0, rss2 - rss1);
    assert!(t_parse + t_load < 10.0, "normal load is not near-linear");
    // 4.5e8 materialised pairs would need well over a gigabyte.
    assert!(rss1 - rss0 < 400.0, "normal load materialised dense reachability ({:.1} MB)", rss1 - rss0);
    assert!(rss2 - rss0 < 600.0, "validation materialised dense reachability ({:.1} MB)", rss2 - rss0);
    // The model samples and scores through the factored paths without lowering.
    let mut s = SamplerV3::new(&f, Backend::Bitsliced).unwrap();
    let st = s.sample_stats(2048, 5, 2).unwrap();
    assert!(st.det_ones > 0);
    assert_eq!(st, SamplerV3::new(&f, Backend::Sparse).unwrap().sample_stats(2048, 5, 1).unwrap());
    let sp = SamplerV3::new(&f, Backend::Sparse).unwrap();
    let mut sc = ScorerV3::new(&f);
    for (k, ids) in [vec![0u32], vec![17, 2999], vec![n as u32 - 1], vec![5, 15_000, 29_999]].into_iter().enumerate() {
        let row = sp.sample_fired(&ids, k as u64).unwrap();
        // Line i activates exactly the axes whose chain node lies at or after i.
        let c = f.compose_ref(&ids).unwrap();
        for a in 0..naxes {
            let want = ids.iter().filter(|&&i| (i as usize) <= (a + 1) * stride - 1).count() % 2;
            assert_eq!(c.eta[a] as usize, want, "axis {a} exponent for lines {ids:?}");
        }
        let dets = vec![row[0]];
        for corr in [Correction::None, Correction::R2b, Correction::Optimal] {
            let x = sc.score(&ids, &ids, &dets, corr).unwrap();
            assert!(x.score > 0.0, "truth = hyp must score positively ({corr:?}, lines {ids:?})");
        }
    }
    check_causal("case24", &f, 6, 24);
}

/// Case 25: overlapping `CCZ` support cancellation: canonical predicates stay consistent with the
/// lowering, uncorrected laws match `XdemFile`, the `xdem 2` contract is retained.
#[test]
fn case25_overlapping_ccz_supports() {
    let stim = "R 0 1\nRX 2 3\nR 4\nX_ERROR(0.1) 0 1\nCCZ 0 1 2\nX_ERROR(0.06) 0\nCCZ 0 1 3\nZ_ERROR(0.05) 2 3\nX_ERROR(0.05) 4\nMX 2 3\nM 0 1 4\nDETECTOR rec[-5]\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-4]\nOBSERVABLE_INCLUDE(1) rec[-3]\nOBSERVABLE_INCLUDE(2) rec[-2]\n";
    let p = full_check("case25", stim, Opt { max_k: 4, ..STD });
    let v3 = &p.v3;
    // Canonical consistency (also checked inside the harness against the lowered legacy model).
    let norm = v3.norm();
    assert_eq!(norm.num_rotating, v3.num_rotating());
    assert_eq!(v3.rotatable_axes().len() >= v3.late_axes().len(), true);
    assert_eq!(v3.invisible_residues(), xtim_rs::invisible_residues(&lower::lower_to_v1(v3).unwrap().file));
    let (avail, why) = v3.r2b_available();
    assert_eq!(avail, validate::validate(v3, true, true).is_ok(), "{why}");
    // Cancelling pair: the same CCZ twice with a fault only in front: the supports cancel exactly.
    let cancel = "R 0 1\nRX 2\nR 4\nX_ERROR(0.1) 0 1\nCCZ 0 1 2\nCCZ 0 1 2\nZ_ERROR(0.05) 2\nX_ERROR(0.05) 4\nMX 2\nM 0 1 4\nDETECTOR rec[-4]\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-3]\nOBSERVABLE_INCLUDE(1) rec[-2]\n";
    let q = full_check("case25/cancel", cancel, Opt { max_k: 3, ..STD });
    assert_eq!(q.v3.num_rotating(), 0);
    assert!(q.v3.late_axes().is_empty() && q.v3.invisible_residues() == 0 && q.v3.r2b_available().0);
    // xdem 2 open-port contract of the same overlapping gadget is untouched.
    let spec = xtim_rs::open_port::OpenPortSpec::bare("X_ERROR(0.1) 0 1\nCCZ 0 1 2\nCCZ 0 1 3\nX_ERROR(0.05) 2 3", "CCZ 0 1 2 CCZ 0 1 3", &[0, 1, 2, 3]).unwrap();
    let f2 = xtim_rs::open_port::compile_open_port(&spec).unwrap();
    assert!(xtim_rs::open_port::emit_v2(&f2).starts_with("xdem 2 "));
}

// =================================================================================================
// Corpus-level harness runs (skipped when the corpus is not present)
// =================================================================================================

#[test]
fn corpus_small_full_harness() {
    for (name, exact) in [
        ("ccz_toy_obs", true),
        ("ex422_obs", true),
        ("ch_cultivation", true),
        ("cultivation_d3", true),
        ("code_switching", true),
        ("distillation_15_1_3", true),
        ("cultivation_d5", true),
        ("surgery_d3", false),
    ] {
        let Some(stim) = read_corpus_circuit(name) else {
            eprintln!("corpus circuit {name} not available; skipping");
            continue;
        };
        let p = compile_pair(&stim);
        let v3 = &p.v3;
        validate::validate(v3, true, v3.r2b_available().0).unwrap();
        check_roundtrips(v3);
        check_predicates(v3);
        check_samplers(name, v3, false, 0xC0 ^ name.len() as u64);
        let set = random_line_shots(v3, 300, 0xC1 ^ name.len() as u64);
        score_vs_lowered(name, v3, &set, true);
        score_vs_legacy(name, &p, 300, exact, 0xC2 ^ name.len() as u64);
        let rep = check_causal(name, v3, 12, 0xC3 ^ name.len() as u64);
        eprintln!("{name}: full harness OK ({rep:?})");
    }
}

#[test]
fn corpus_handles_causal() {
    for name in ["surgery_d3", "surgery_d5"] {
        let Some(stim) = read_corpus_circuit(name) else {
            eprintln!("corpus circuit {name} not available; skipping");
            continue;
        };
        let c = compile_stim_to_xdem3(&stim, CompileV3Options { handles: true, ..Default::default() }).unwrap();
        assert!(c.num_handles > 0 && c.model.num_inputs() == c.num_handles);
        validate::validate(&c.model, true, false).unwrap();
        check_roundtrips(&c.model);
        let m = CausalModelV3::new(c.model.clone());
        let n = c.model.d + c.model.o;
        let early = m.earliest_cols(&m.handles);
        let mut r = Rng(0x4A ^ name.len() as u64);
        let mut noise = Vec::new();
        for seed in 0..6u64 {
            let mut pos = xtim_rs::rng::block_pos(seed, xtim_rs::rng::TAG_NOISE, 0);
            m.sample_noise(&mut pos, &mut noise);
            let mut shot = m.shot(&noise, seed);
            let mut cur = 0usize;
            while cur < n {
                let next = (cur + 1 + r.below(n / 3 + 1)).min(n);
                // In-order handles: earliest affected column not yet revealed.
                let hs: Vec<u32> = (0..12)
                    .map(|_| r.below(c.num_handles) as u32)
                    .filter(|&h| early[h as usize] != xtim_rs::xdem3::NONE && early[h as usize] as usize >= cur)
                    .collect();
                shot.fire(&hs).unwrap();
                shot.advance(next).unwrap();
                cur = next;
            }
            assert_eq!(shot.rebuilds(), 0, "in-order handles must not rebuild");
            shot.check_against_law().unwrap();
        }
        eprintln!("{name}: causal handles OK");
    }
}

#[test]
fn consolidated_ccx_and_toffoli_desugaring() {
    // Two CCX gates cancel noiselessly on |++0>, while mid-circuit errors activate non-trivial
    // CCX (H CCZ H) rotation axes.
    let stim_ccz_h = "\
        R 0 1 2
        H 0 1
        X_ERROR(0.05) 0 1 2
        H 2
        CCZ 0 1 2
        H 2
        Z_ERROR(0.05) 2
        X_ERROR(0.05) 0 1
        H 2
        CCZ 0 1 2
        H 2
        H 0 1
        M 0 1 2
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    ";
    let stim_ccx = stim_ccz_h.replace("H 2\n        CCZ 0 1 2\n        H 2", "CCX 0 1 2");
    let stim_tof = stim_ccz_h.replace("H 2\n        CCZ 0 1 2\n        H 2", "TOFFOLI 0 1 2");
    let c_ccz = compile_stim_to_xdem3(stim_ccz_h, CompileV3Options::default()).unwrap().model;
    let c_ccx = compile_stim_to_xdem3(&stim_ccx, CompileV3Options::default()).unwrap().model;
    let c_tof = compile_stim_to_xdem3(&stim_tof, CompileV3Options::default()).unwrap().model;
    assert!(c_ccx.num_rots() > 0, "CCX circuit must produce nontrivial rotations");
    assert_eq!(text::emit_string(&c_ccz), text::emit_string(&c_ccx));
    assert_eq!(text::emit_string(&c_ccz), text::emit_string(&c_tof));
    validate::validate(&c_ccx, true, true).unwrap();
    check_roundtrips(&c_ccx);
}

#[test]
fn consolidated_single_pass_lower_matches_unchecked() {
    for name in ["ch_cultivation", "ccz_toy_obs", "ex422_obs", "cultivation_d5", "bt27", "d4_n3", "surgery_d3"] {
        let Some(stim) = read_corpus_circuit(name) else {
            continue;
        };
        let v3 = compile_stim_to_xdem3(&stim, CompileV3Options::default()).unwrap().model;
        let low1 = validate::validate_and_lower_v1(&v3).unwrap();
        let low2 = lower::lower_to_v1_unchecked(&v3).unwrap();
        assert_eq!(
            xtim_rs::xdem::emit(&low1.file),
            xtim_rs::xdem::emit(&low2.file),
            "{name}: single-pass reverse validate_and_lower_v1 diverged from lower_to_v1_unchecked"
        );
    }
}

#[test]
fn consolidated_ex422_obs_minimal_hidden_and_dag() {
    let Some(stim) = read_corpus_circuit("ex422_obs") else {
        return;
    };
    let v3 = compile_stim_to_xdem3(&stim, CompileV3Options::default()).unwrap().model;
    assert_eq!(v3.r, 3);
    assert_eq!(v3.m, 0, "ex422_obs must prune unused hidden dimensions");
    assert_eq!(v3.nf, 1, "ex422_obs diamond cancellation must collapse fwd DAG to 1 node");
    assert_eq!(v3.nb, 0);
    assert_eq!(v3.num_lines(), 3);
}

#[test]
fn consolidated_bt81_minimal_r_m_and_compact_cache() {
    let Some(stim) = read_corpus_circuit("bt81") else {
        return;
    };
    let v3 = compile_stim_to_xdem3(&stim, CompileV3Options::default()).unwrap().model;
    assert_eq!(v3.r, 87);
    assert_eq!(v3.m, 156);
    assert_eq!(v3.num_axes(), 924);
    assert_eq!(v3.num_rots(), 1176);
    assert!(
        v3.num_lines() <= 135_000,
        "wire-injection reuse should merge bt81 down to <=135k lines, got {}",
        v3.num_lines()
    );
    let blob = bin::encode(&v3, bin::CacheMeta { flags: bin::FLAG_VALIDATED, src_hash: 7, opts: 0, compiler: 0 });
    assert!(
        blob.len() < 4_500_000,
        "compact varint binary cache for bt81 should be <4.5 MB, got {} bytes",
        blob.len()
    );
    let (dec, _) = bin::decode(&blob).unwrap();
    assert_eq!(dec, v3);
}

#[test]
fn consolidated_damaged_caches_and_malformed_texts_rejected() {
    let stim = "\
        R 0 1
        X_ERROR(0.05) 0
        T 0
        CNOT 0 1
        M 0 1
        DETECTOR rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    ";
    let v3 = compile_stim_to_xdem3(stim, CompileV3Options::default()).unwrap().model;
    let blob = bin::encode(&v3, bin::CacheMeta::default());
    // Truncations at every boundary
    for cut in [0, 7, 12, 47, blob.len() / 2, blob.len() - 9, blob.len() - 1] {
        assert!(bin::decode(&blob[..cut]).is_err(), "accepted truncated cache of len {cut}");
    }
    // Single-bit flips across header, body, checksum
    for pos in [0, 8, 12, 40, blob.len() / 2, blob.len() - 1] {
        let mut bad = blob.clone();
        bad[pos] ^= 1;
        assert!(bin::decode(&bad).is_err(), "accepted bit-flipped cache at byte {pos}");
    }
    // Trailing junk
    let mut junk = blob.clone();
    junk.push(0);
    assert!(bin::decode(&junk).is_err(), "accepted cache with trailing byte");

    // Malformed canonical text records
    let bad_texts = [
        "xdem 2 detectors 1 observables 0 gauge 1 hidden 0 tc 1 rtc 1 fwd 1 bwd 0\n",
        "xdem 3 detectors 1 observables 0 gauge 1 hidden 0 tc 2 rtc 0 fwd 1 bwd 0\nerror(0.1) D0\n",
        "xdem 3 detectors 1 observables 0 gauge 1 hidden 0 tc 1 rtc 1 fwd 1 bwd 0\naxis Q0\n",
        "xdem 3 detectors 1 observables 0 gauge 1 hidden 0 tc 1 rtc 1 fwd 2 bwd 0\naxis Q0 img D0 gauge g0\nF0 = F0 ^ F1\n",
        "xdem 3 detectors 1 observables 0 gauge 1 hidden 0 tc 1 rtc 1 fwd 1 bwd 0\naxis Q0 img D0 gauge g0\nrot +Q0 if F0\nrot -Q0 if F0\n",
        "xdem 3 detectors 1 observables 0 gauge 1 hidden 0 tc 1 rtc 0 fwd 1 bwd 0\naxis Q0 img D0 gauge g0\ninput 0 D0\ninput 0 D0\n",
        "xdem 3 detectors 1 observables 0 gauge 1 hidden 0 tc 1 rtc 0 fwd 1 bwd 0\naxis Q0 img D0 gauge g0\nerror(1.5) D0\n",
        "xdem 3 detectors 1 observables 0 gauge 1 hidden 0 tc 1 rtc 0 fwd 1 bwd 0\naxis Q0 img D0\n",
    ];
    for (idx, txt) in bad_texts.iter().enumerate() {
        assert!(
            text::parse(txt.as_bytes()).is_err(),
            "malformed xdem 3 text #{idx} was erroneously accepted"
        );
    }
}

#[test]
fn consolidated_flat_stats_1t_equals_4t_bit_exact() {
    for name in ["ch_cultivation", "cultivation_d5", "bt27"] {
        let Some(stim) = read_corpus_circuit(name) else {
            continue;
        };
        let v3 = compile_stim_to_xdem3(&stim, CompileV3Options::default()).unwrap().model;
        let mut s1 = SamplerV3::with_shots(&v3, Backend::Flat, 10_000).unwrap();
        let mut s4 = SamplerV3::with_shots(&v3, Backend::Flat, 10_000).unwrap();
        let r1 = s1.sample_stats(10_000, 999, 1).unwrap();
        let r4 = s4.sample_stats(10_000, 999, 4).unwrap();
        assert_eq!(r1, r4, "{name}: FlatDense 1T vs 4T sample_stats diverged");
    }
}
