//! Adversarial regression suite for the minimal open-port core:
//!
//! 1. Wide Pauli frames (96 and 136 syndrome bits, crossing `BitMask::Inline -> Heap`): compile,
//!    `parse_v2 ∘ emit_v2`, contract certification, `apply_lines_with_scratch` and multi-seam
//!    `Runner::run_fast` against exact GF(2) physics of the codes.
//! 2. The `eta == 2` fold and the structural `InstrumentCache` (shared `(Od, sigma)` with different
//!    `Ev` and affine parts) against the physical oracle, `kraus_branches` and `choi_of_lines`; the
//!    measured cache speedup on RM15 `T^⊗15` with an X-type frame and a rotating fault.
//! 3. Matrix-free `single_fault_table` against dense Kraus branches + Pauli decomposition.
//! 4. Stitched `WindowDem`s against monolithic Stim compiles of the same physical circuit, overlapping
//!    sliding windows on noisy `run_fast` shots, RM15 seams, refusal diagnostics, and the support-local
//!    `conjugate_pauli` behind the window's logical push-forward.

mod study_common;

use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

use study_common::*;
use xtim_rs::compiler::{compile_stim_to_xdem, CompileOptions};
use xtim_rs::open_port::verify::{choi_of_lines, circuit_matrix, kraus_branches, lpauli_matrix, CMatrix};
use xtim_rs::open_port::{
    compile_open_port, emit_v2, parse_v2, BitMask, CodeBlock, Composite, Contract, Correction, Cx,
    FaultSite, InstrumentCache, LPauli, LogicalCircuit, LogicalState, OpenPortGadget, OpenPortModel,
    OpenPortSpec, OutcomeKey, Runner, SeamSpec, ShotRng, ShotScratch, WindowDem, WindowStep,
};
use xtim_rs::xdem::XdemFile;

// ============================================================================
// Shared helpers
// ============================================================================

/// Rotated surface code of odd distance `d` (qubit `r * d + c`): checkerboard bulk plaquettes, weight-2
/// X boundaries top/bottom, Z boundaries left/right; `X_L` = column 0, `Z_L` = row 0.
fn rsc(d: usize) -> CssCode {
    let q = |r: usize, c: usize| r * d + c;
    let (mut xs, mut zs) = (Vec::new(), Vec::new());
    for r in 0..d - 1 {
        for c in 0..d - 1 {
            let m = mask(&[q(r, c), q(r, c + 1), q(r + 1, c), q(r + 1, c + 1)]);
            if (r + c) % 2 == 0 {
                xs.push(m);
            } else {
                zs.push(m);
            }
        }
    }
    for i in 0..d - 1 {
        if i % 2 == 1 {
            xs.push(mask(&[q(0, i), q(0, i + 1)]));
        }
        if (d - 1 + i) % 2 == 0 {
            xs.push(mask(&[q(d - 1, i), q(d - 1, i + 1)]));
        }
        if i % 2 == 0 {
            zs.push(mask(&[q(i, 0), q(i + 1, 0)]));
        }
        if (i + d - 1) % 2 == 1 {
            zs.push(mask(&[q(i, d - 1), q(i + 1, d - 1)]));
        }
    }
    let lx = mask(&(0..d).map(|r| q(r, 0)).collect::<Vec<_>>());
    let lz = mask(&(0..d).map(|c| q(0, c)).collect::<Vec<_>>());
    let code = CssCode { n: d * d, xs, zs, lx, lz };
    code.check();
    code
}

/// Transversal-H image of a CSS code (stabilizer types and logical directions swap).
fn flipped(c: &CssCode) -> CssCode {
    CssCode {
        n: c.n,
        xs: c.zs.clone(),
        zs: c.xs.clone(),
        lx: c.lz,
        lz: c.lx,
    }
}

/// One extraction round of `b` (ancilla `anc[i]` measures stabilizer `i`, X stabilizers first). Detector
/// `i` XORs the extra records `prev[i]` (missing / empty = raw time-boundary detector).
fn round(c: &mut Circ, b: &Block, anc: &[usize], p: f64, prev: &[Vec<usize>]) -> Vec<usize> {
    let nx = b.code.xs.len();
    c.dep1(p, &b.qubits);
    c.r(anc);
    c.xerr(p, anc);
    c.g1n(G1::H, &anc[..nx], p);
    for (i, &m) in b.code.xs.iter().enumerate() {
        for j in sup_of(m) {
            c.cxn(&[(anc[i], b.q(j))], p);
        }
    }
    for (i, &m) in b.code.zs.iter().enumerate() {
        for j in sup_of(m) {
            c.cxn(&[(b.q(j), anc[nx + i])], p);
        }
    }
    c.g1n(G1::H, &anc[..nx], p);
    let rec = c.m(p, anc);
    for (i, &r) in rec.iter().enumerate() {
        let mut d = prev.get(i).cloned().unwrap_or_default();
        d.push(r);
        c.det(&d);
    }
    rec
}

/// `n` rounds; the first XORs `prev`, later ones compare consecutive rounds. Returns the last records.
fn rounds(c: &mut Circ, b: &Block, anc: &[usize], p: f64, n: usize, prev: &[Vec<usize>]) -> Vec<usize> {
    let mut last = round(c, b, anc, p, prev);
    for _ in 1..n {
        let pv: Vec<Vec<usize>> = last.iter().map(|&r| vec![r]).collect();
        last = round(c, b, anc, p, &pv);
    }
    last
}

fn spec_of(body: &Circ, ideal: &str, input: &InputSide, out: CodeBlock, contract: Contract) -> OpenPortSpec {
    let k = input.qubits.len();
    OpenPortSpec {
        k,
        body: body.to_stim(),
        ideal: LogicalCircuit::parse(ideal, k).unwrap(),
        input_qubits: input.qubits.clone(),
        input_encoder: input.encoder.to_stim(),
        input_code: Some(input.code.clone()),
        input_frame: input.frame,
        output_code: out,
        contract,
    }
}

fn model_of(spec: &OpenPortSpec) -> OpenPortModel {
    let f = compile_open_port(spec).unwrap_or_else(|e| panic!("compile failed: {e}"));
    let text = emit_v2(&f);
    let back = parse_v2(&text).unwrap_or_else(|e| panic!("parse_v2 failed: {e}"));
    assert_eq!(emit_v2(&back), text, "parse_v2 ∘ emit_v2 is not the identity");
    OpenPortModel::new(back).unwrap()
}

fn bm(bits: impl IntoIterator<Item = usize>) -> BitMask {
    let mut m = BitMask::ZERO;
    for b in bits {
        m.flip(b);
    }
    m
}

fn bits_below(m: &BitMask, n: usize) -> BitMask {
    bm(m.iter_ones().filter(|&b| b < n))
}

fn shifted_down(m: &BitMask, off: usize) -> BitMask {
    bm(m.iter_ones().filter(|&b| b >= off).map(|b| b - off))
}

fn xor_prob(a: f64, b: f64) -> f64 {
    a * (1.0 - b) + b * (1.0 - a)
}

/// Generic normalized `k`-qubit state with all amplitudes nonzero and distinct phases.
fn psi(k: usize) -> LogicalState {
    let dim = 1usize << k;
    let mut a: Vec<Cx> = (0..dim)
        .map(|i| Cx::new(1.0 + 0.37 * i as f64, 0.61 - 0.23 * (i as f64).sqrt()))
        .collect();
    let n = a.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
    for x in &mut a {
        *x = *x * (1.0 / n);
    }
    LogicalState::from_amps(a).unwrap()
}

fn fidelity(a: &[Cx], b: &[Cx]) -> f64 {
    let mut ip = Cx::ZERO;
    for (x, y) in a.iter().zip(b) {
        ip += x.conj() * *y;
    }
    let na: f64 = a.iter().map(|x| x.norm_sqr()).sum();
    let nb: f64 = b.iter().map(|x| x.norm_sqr()).sum();
    ip.norm_sqr() / (na * nb)
}

fn hash2(a: u64, b: usize) -> u64 {
    xtim_rs::rng::mix(a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b as u64)
}

// ============================================================================
// 1. Wide Pauli frames: 96 (two d = 7 blocks) and 136 (d = 9, 7, 3) syndrome bits
// ============================================================================

struct Wide {
    blocks: Vec<Block>,
    anc: Vec<Vec<usize>>,
    /// Syndrome (and round-0 detector) offset of each block.
    off: Vec<usize>,
    n_s: usize,
}

impl Wide {
    fn new(ds: &[usize]) -> Self {
        let mut q = 0;
        let mut blocks = Vec::new();
        for &d in ds {
            blocks.push(Block::new(rsc(d), (q..q + d * d).collect()));
            q += d * d;
        }
        let (mut anc, mut off, mut n_s) = (Vec::new(), Vec::new(), 0);
        for b in &blocks {
            anc.push((q..q + b.n_stabs()).collect());
            off.push(n_s);
            q += b.n_stabs();
            n_s += b.n_stabs();
        }
        Self { blocks, anc, off, n_s }
    }

    fn input(&self) -> InputSide {
        let mut encoder = Circ::new();
        for b in &self.blocks {
            css_encoder(&mut encoder, b, 0.0);
        }
        let refs: Vec<&Block> = self.blocks.iter().collect();
        let mut code = code_block(&refs, &[], false);
        for b in &self.blocks {
            let (dz, dx) = destabs(&b.code);
            let s = |t: char, m: u128| sup_of(m).iter().map(|&j| format!("{t}{}", b.q(j))).collect::<Vec<_>>().join("*");
            code.destabilizers.extend(dz.iter().map(|&m| s('Z', m)).chain(dx.iter().map(|&m| s('X', m))));
        }
        InputSide {
            qubits: self.blocks.iter().map(|b| b.encoder_input()).collect(),
            encoder,
            code,
            frame: true,
        }
    }

    /// `pre` single-qubit faults, one noiseless round on every block, `post` faults.
    fn spec(&self, pre: &[(char, usize)], post: &[(char, usize)]) -> OpenPortSpec {
        let err = |c: &mut Circ, f: &[(char, usize)]| {
            for &(b, q) in f {
                if b == 'X' {
                    c.xerr(0.01, &[q]);
                } else {
                    c.zerr(0.01, &[q]);
                }
            }
        };
        let mut body = Circ::new();
        err(&mut body, pre);
        for (b, a) in self.blocks.iter().zip(&self.anc) {
            round(&mut body, b, a, 0.0, &[]);
        }
        err(&mut body, post);
        let refs: Vec<&Block> = self.blocks.iter().collect();
        spec_of(&body, "I", &self.input(), code_block(&refs, &[], false), Contract::PauliFrame)
    }

    /// Exact syndrome of a single-qubit `X` / `Z` on physical qubit `q` (independent GF(2) physics).
    fn syndrome_of(&self, b: char, q: usize) -> BitMask {
        let mut m = BitMask::ZERO;
        for (bi, blk) in self.blocks.iter().enumerate() {
            let Some(l) = blk.qubits.iter().position(|&x| x == q) else { continue };
            let nx = blk.code.xs.len();
            let (stabs, base) = if b == 'X' { (&blk.code.zs, nx) } else { (&blk.code.xs, 0) };
            for (i, &s) in stabs.iter().enumerate() {
                if (s >> l) & 1 == 1 {
                    m.flip(self.off[bi] + base + i);
                }
            }
        }
        m
    }

    /// Logical Pauli of a single-qubit `X` / `Z` relative to the chosen representatives (an `X` on
    /// `Z_L`'s support flips the `Z_j` Bell check, i.e. acts as `X_j`; dually for `Z`).
    fn logical_of(&self, b: char, q: usize) -> LPauli {
        let (mut x, mut z) = (0u64, 0u64);
        for (j, blk) in self.blocks.iter().enumerate() {
            let Some(l) = blk.qubits.iter().position(|&y| y == q) else { continue };
            if b == 'X' && (blk.code.lz >> l) & 1 == 1 {
                x |= 1 << j;
            }
            if b == 'Z' && (blk.code.lx >> l) & 1 == 1 {
                z |= 1 << j;
            }
        }
        LPauli::hermitian(x, z)
    }
}

/// Destabilizers by a direct GF(2) solve (`study_common`'s coset minimization is `2^{#stabs}`):
/// Z-type `t_i` with `<x_j, t_i> = [i == j]`, `<X_L, t_i> = 0`, and dually X-type for the Z stabilizers.
fn destabs(c: &CssCode) -> (Vec<u128>, Vec<u128>) {
    let solve = |rows: &[u128], logical: u128| -> Vec<u128> {
        // Row-reduce [rows; logical] tracking combinations; solution for e_i is a fixed vector.
        let mut sys: Vec<(u128, u128)> = rows.iter().enumerate().map(|(i, &r)| (r, 1u128 << i)).collect();
        sys.push((logical, 0));
        let mut piv: Vec<(usize, u128, u128)> = Vec::new();
        for (mut r, mut cb) in sys {
            for &(p, pr, pc) in &piv {
                if (r >> p) & 1 == 1 {
                    r ^= pr;
                    cb ^= pc;
                }
            }
            assert!(r != 0, "dependent stabilizers");
            let p = r.trailing_zeros() as usize;
            for e in piv.iter_mut() {
                if (e.1 >> p) & 1 == 1 {
                    e.1 ^= r;
                    e.2 ^= cb;
                }
            }
            piv.push((p, r, cb));
        }
        // Rows are now in RREF over pivot columns: v = sum_{pivots p with b_p = 1} e_p solves R v = b.
        (0..rows.len())
            .map(|i| piv.iter().filter(|e| (e.2 >> i) & 1 == 1).fold(0u128, |v, e| v | (1u128 << e.0)))
            .collect()
    };
    (solve(&c.xs, c.lx), solve(&c.zs, c.lz))
}

fn assert_canonical(m: &BitMask) {
    let heap = !m.is_inline();
    assert_eq!(heap, m.highest_bit().is_some_and(|h| h >= 128), "non-canonical BitMask {m:?}");
    assert_eq!(m, &BitMask::from_words(&m.to_padded_words(5)), "BitMask round trip");
}

#[test]
fn wide_frames_cross_64_and_128_bits() {
    for ds in [&[7usize, 7][..], &[9, 7, 3][..]] {
        let w = Wide::new(ds);
        let k = ds.len();
        // Independent check of the input code: destabilizer j anticommutes exactly with stabilizer j.
        let n_phys = w.anc.last().unwrap().last().unwrap() + 1;
        let code = w.input().code;
        let stabs: Vec<_> = code.stabilizers.iter().map(|s| pauli_of(s, n_phys)).collect();
        for (j, t) in code.destabilizers.iter().enumerate() {
            let t = pauli_of(t, n_phys);
            for (i, s) in stabs.iter().enumerate() {
                assert_eq!(t.commutes_with(s), i != j, "destabilizer {j} vs stabilizer {i}");
            }
        }
        let (first, last) = (&w.blocks[0], w.blocks.last().unwrap());
        let pre = [('X', last.q(4)), ('Z', first.q(10))];
        let post = [('X', w.blocks[k / 2].q(3))];
        let t0 = Instant::now();
        let spec = w.spec(&pre, &post);
        let (file, map) = xtim_rs::open_port::compile_open_port_traced(&spec).unwrap();
        let compile_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!((file.port.syndrome.len(), file.n_in, file.core.d), (w.n_s, w.n_s, w.n_s));
        let text = emit_v2(&file);
        let back = parse_v2(&text).unwrap();
        assert_eq!(emit_v2(&back), text);
        let model = OpenPortModel::new(back).unwrap();
        println!(
            "METRIC wide {ds:?}: n_s = n_in = d = {}, lines = {}, compile {compile_ms:.1} ms, {} bytes",
            w.n_s,
            model.file.core.num_lines(),
            text.len()
        );

        // Exact images of every input line and of each single fault.
        let line_of = |site: usize, f: (char, usize)| -> usize {
            map.find(FaultSite::Noise { site, slot: 0 }, &[f]).and_then(|bf| bf.line).expect("traced line")
        };
        // (line, detectors, syndrome, logical)
        let mut faults: Vec<(usize, BitMask, BitMask, LPauli)> = Vec::new();
        for (site, &f) in pre.iter().enumerate() {
            let s = w.syndrome_of(f.0, f.1);
            faults.push((line_of(site, f), s.clone(), s, w.logical_of(f.0, f.1)));
        }
        let f = post[0];
        faults.push((line_of(pre.len(), f), BitMask::ZERO, w.syndrome_of(f.0, f.1), w.logical_of(f.0, f.1)));
        assert!(faults.iter().any(|f| f.2.highest_bit().unwrap() >= 64));

        let gad = OpenPortGadget::new(model.file.clone(), 3).unwrap();
        let qubits: Vec<usize> = (0..k).collect();
        let mut scratch = ShotScratch::for_model(&model);
        let mut rng = ShotRng::new(5);
        let ps = psi(k);
        let mut check = |ids: &[usize], det: &BitMask, syn: &BitMask, log: LPauli| {
            let mut st = ps.clone();
            let (key, odd) = gad.apply_lines_with_scratch(&mut st, &qubits, ids, &mut rng, &mut scratch).unwrap();
            assert_eq!(odd, 0);
            assert_eq!((&key.detectors, &key.syndrome), (det, syn), "ids {ids:?}");
            assert_canonical(&key.detectors);
            assert_canonical(&key.syndrome);
            let mut want = ps.clone();
            want.apply_pauli(&log, &qubits);
            assert!(fidelity(&st.amps, &want.amps) > 1.0 - 1e-14, "ids {ids:?}: logical action != {log}");
        };
        for j in 0..w.n_s {
            check(&[j], &bm([j]), &bm([j]), LPauli::IDENTITY);
        }
        for (l, d, s, lg) in &faults {
            check(&[*l], d, s, *lg);
        }
        // Unsorted multi-line composite with frame bits above 64 and 128 (repeats cancel).
        let hi = w.n_s - 1;
        let (mut d, mut s, mut lg) = (bm([0, 65, hi]), bm([0, 65, hi]), LPauli::IDENTITY);
        let mut ids = vec![hi, faults[0].0, 65, 0, faults[2].0, 7, 7];
        for f in [&faults[0], &faults[2]] {
            d ^= &f.1;
            s ^= &f.2;
            lg = lg.mul(&f.3);
        }
        check(&ids, &d, &s, lg);
        ids.push(faults[0].0);
        d ^= &faults[0].1;
        s ^= &faults[0].2;
        check(&ids, &d, &s, lg.mul(&faults[0].3));

        // Multi-seam Runner::run_fast on the noiseless gadget: frames above 64 / 128 carried exactly.
        let quiet = model_of(&w.spec(&[], &[]));
        let mut g = OpenPortGadget::new(quiet.file.clone(), 9).unwrap();
        let frame0 = bm([0, 63, 64, 95, 127, 128, 135].into_iter().filter(|&b| b < w.n_s));
        let flip = bm([64, hi]);
        let mut run = Runner::new(ps.clone(), 11);
        run.frame = frame0.clone();
        let k1 = run.run_fast(&mut g, &qubits, &mut |_| Correction::default()).unwrap();
        assert_eq!((&k1.detectors, &k1.syndrome, &run.frame), (&frame0, &frame0, &frame0));
        let k2 = run
            .run_fast(&mut g, &qubits, &mut |_| Correction {
                logical: LogicalCircuit::identity(),
                frame_flip: flip.clone(),
            })
            .unwrap();
        assert_eq!(k2.syndrome, frame0);
        let frame2 = &frame0 ^ &flip;
        assert_eq!(run.frame, frame2);
        let k3 = run.run_fast(&mut g, &qubits, &mut |_| Correction::default()).unwrap();
        assert_eq!((&k3.detectors, &k3.syndrome), (&frame2, &frame2));
        assert!(fidelity(&run.state.amps, &ps.amps) > 1.0 - 1e-14);
        run.frame = bm([w.n_s]);
        assert!(run.run_fast(&mut g, &qubits, &mut |_| Correction::default()).is_err(), "frame bit beyond n_in");

        // Noisy multi-seam shots: every step's key is the exact XOR of its frame and fired faults.
        let mut g = OpenPortGadget::new(model.file.clone(), 13).unwrap();
        let by_line: HashMap<usize, (BitMask, BitMask)> =
            faults.iter().map(|(l, d, s, _)| (*l, (d.clone(), s.clone()))).collect();
        let mut fired_total = 0usize;
        for shot in 0..400u64 {
            let mut run = Runner::new(ps.clone(), shot);
            let mut frame = bm((0..w.n_s).filter(|&b| hash2(shot, b) % 5 == 0));
            run.frame = frame.clone();
            for _ in 0..3 {
                let key = run.run_fast(&mut g, &qubits, &mut |_| Correction::default()).unwrap();
                let (mut d, mut s) = (frame.clone(), frame.clone());
                for l in g.last_fired().iter().filter(|&&l| l >= model.file.n_in) {
                    let (fd, fs) = &by_line[l];
                    d ^= fd;
                    s ^= fs;
                    fired_total += 1;
                }
                assert_eq!((&key.detectors, &key.syndrome), (&d, &s), "shot {shot}");
                assert_eq!(run.frame, s);
                frame = s;
            }
        }
        println!("METRIC wide {ds:?}: 400 x 3 noisy seams, {fired_total} fired faults, all keys exact");
        assert!(fired_total > 0, "no fault fired in the noisy multi-seam run");
    }
}

// ============================================================================
// RM15 [[15,1,3]] with transversal T (= logical T_DAG), flagged extraction
// ============================================================================

const RANC: usize = 15; // data 0..15, ancilla 15, flag 16
const RFLAG: usize = 16;

fn rm15() -> CssCode {
    let a = |i: usize| (0..15usize).filter(|&j| ((j + 1) >> i) & 1 == 1).fold(0u128, |m, j| m | (1u128 << j));
    let xs: Vec<u128> = (0..4).map(a).collect();
    let mut zs = xs.clone();
    for i in 0..4 {
        for k in i + 1..4 {
            zs.push(a(i) & a(k));
        }
    }
    let all = (1u128 << 15) - 1;
    let c = CssCode { n: 15, xs, zs, lx: all, lz: all };
    c.check();
    c
}

fn rm_block() -> Block {
    Block::new(rm15(), (0..15).collect())
}

fn rm_input() -> InputSide {
    let b = rm_block();
    let mut encoder = Circ::new();
    css_encoder(&mut encoder, &b, 0.0);
    InputSide { qubits: vec![b.encoder_input()], encoder, code: code_block(&[&b], &[], true), frame: true }
}

fn rm_code() -> CodeBlock {
    code_block(&[&rm_block()], &[], false)
}

/// `pauli_frame` RM15 gadget on the frame input.
fn rm_model(body: &Circ, ideal: &str) -> OpenPortModel {
    model_of(&spec_of(body, ideal, &rm_input(), rm_code(), Contract::PauliFrame))
}

/// DEPOLARIZE1 before and after T^⊗15, then (optionally) one flagged round of all 14 stabilizers.
fn rm_t_body(p: f64, extract: bool) -> Circ {
    let b = rm_block();
    let mut c = Circ::new();
    c.dep1(p, &b.qubits);
    c.g1(G1::T, &b.qubits);
    c.dep1(p, &b.qubits);
    if extract {
        flagged_round(&mut c, &b, RANC, RFLAG, p);
    }
    c
}

fn rm_qec_body(p: f64) -> Circ {
    let b = rm_block();
    let mut c = Circ::new();
    c.dep1(p, &b.qubits);
    flagged_round(&mut c, &b, RANC, RFLAG, p);
    c
}

/// One-step oracle chain of `g` on logical qubits `lq` with one representative physical fault per core
/// line of `lines` (independent `FramedSuperposition` oracle: keys, probabilities, states incl. phases).
fn oracle_lines(g: &Gadget, lines: &[usize], lq: Vec<usize>, refs: (Vec<Host>, LogicalState, xtim_rs::FramedSuperposition)) -> CmpStats {
    let faults: Vec<_> = lines
        .iter()
        .map(|&l| g.map.faults.iter().find(|f| f.line == Some(l)).expect("line has provenance"))
        .collect();
    let (hosts, open0, phys0) = refs;
    let chain = Chain { n_phys: phys0.n(), steps: vec![Step::Run(RunStep { g, lq, faults })], hosts, open0, phys0 };
    compare_chain(&chain, &format!("{} {lines:?}", g.name))
}

fn is_rotating(f: &XdemFile, i: usize) -> bool {
    f.rot_off[i] != f.rot_off[i + 1] || f.late_off[i] != f.late_off[i + 1]
}

/// Dense Choi matrices of every Kraus branch of a (possibly cached) shot instrument (`K_nu V`).
fn choi_of_inst(m: &OpenPortModel, inst: &xtim_rs::open_port::ShotInstrument) -> BTreeMap<OutcomeKey, CMatrix> {
    let k = m.k;
    let dim = 1usize << k;
    let qubits: Vec<usize> = (0..k).collect();
    let vm = circuit_matrix(&m.file.port.ideal, k);
    let mut out: BTreeMap<OutcomeKey, CMatrix> = BTreeMap::new();
    for nu_i in 0u64..(1u64 << inst.rho()) {
        let nu = vec![nu_i];
        let g = inst.g_all(&nu);
        if g.iter().all(|x| x.is_none()) {
            continue;
        }
        let (key, post) = inst.outcome(&nu);
        let mut v = vec![Cx::ZERO; dim * dim];
        for x in 0..dim {
            let proj = inst.project_all(&vm.column(x), &qubits);
            let mut col = vec![Cx::ZERO; dim];
            for (lam, gv) in g.iter().enumerate() {
                if let Some(gc) = gv {
                    for (o, &a) in col.iter_mut().zip(&proj[lam]) {
                        *o += *gc * a;
                    }
                }
            }
            post.apply(&mut col, &qubits);
            for (y, &a) in col.iter().enumerate() {
                v[y + dim * x] = a;
            }
        }
        out.entry(key).or_insert_with(|| CMatrix::zeros(dim * dim)).add_outer(&v, 1.0 / dim as f64);
    }
    out
}

fn eta_even2(c: &Composite) -> Vec<usize> {
    (0..c.eta.len()).filter(|&a| c.eta[a] == 2).collect()
}

fn odd_count(c: &Composite) -> usize {
    c.eta.iter().filter(|&&e| e & 1 == 1).count()
}

/// The structural cache key `(Od, sigma)`: eta masked to its odd entries.
fn odd_key(c: &Composite) -> Vec<u8> {
    c.eta.iter().map(|&e| if e & 1 == 1 { e } else { 0 }).collect()
}

/// Shared-scratch production path, cached-vs-uncached instrument, Choi and Kraus parity for a group of
/// composites that must all share one structural `InstrumentCore`. Returns the number of distinct `Ev`
/// sets and of distinct affine parts `(d, s, lx, lz)` in the group.
fn check_cache_group(m: &OpenPortModel, lq: &[usize], ps: &LogicalState, members: &[Vec<usize>]) -> (usize, usize) {
    let gad = OpenPortGadget::new(m.file.clone(), 1).unwrap();
    let mut scratch = ShotScratch::for_model(m);
    let mut rng = ShotRng::new(23);
    let mut cache = InstrumentCache::new(8);
    let mut kbuf = Vec::new();
    let mut first: Option<std::sync::Arc<xtim_rs::open_port::InstrumentCore>> = None;
    let mut evs = std::collections::BTreeSet::new();
    let mut affs = std::collections::BTreeSet::new();
    for ids in members {
        let c = m.compose(ids);
        let cached = m.instrument_cached(&c, &mut cache, &mut kbuf).unwrap();
        let plain = m.instrument(&c).unwrap();
        evs.insert(eta_even2(&c));
        affs.insert((cached.base_d.clone(), cached.base_s.clone(), cached.base_lx, cached.base_lz));
        assert_eq!(
            (&cached.base_d, &cached.base_s, cached.base_lx, cached.base_lz),
            (&plain.base_d, &plain.base_s, plain.base_lx, plain.base_lz)
        );
        assert_eq!((cached.m(), cached.rho(), &cached.core.gens), (plain.m(), plain.rho(), &plain.core.gens));
        let fc = first.get_or_insert_with(|| std::sync::Arc::clone(&cached.core));
        assert!(std::sync::Arc::ptr_eq(fc, &cached.core), "shared (Od, sigma) must hit the cache: {ids:?}");
        for nu_i in 0u64..(1u64 << cached.rho()) {
            let nu = [nu_i];
            assert_eq!(cached.g_all(&nu), plain.g_all(&nu));
            assert_eq!(cached.outcome(&nu), plain.outcome(&nu));
        }
        // Exact conditional Choi parity of the cached instrument vs the verification path.
        let jc = choi_of_inst(m, &cached);
        let jv = choi_of_lines(m, ids).unwrap();
        assert_eq!(jc.keys().collect::<Vec<_>>(), jv.keys().collect::<Vec<_>>(), "{ids:?}: Choi keys");
        for (kk, a) in &jc {
            assert!(a.max_abs_diff(&jv[kk]) < 1e-12, "cached Choi differs for {ids:?}");
        }
        // Production path with a shared scratch (cache warmed by the other members).
        let kb = kraus_branches(m, &c).unwrap();
        for _ in 0..12 {
            let mut st = ps.clone();
            let (key, odd) = gad.apply_lines_with_scratch(&mut st, lq, ids, &mut rng, &mut scratch).unwrap();
            assert_eq!(odd, cached.m());
            let best = kb
                .iter()
                .filter(|(k2, _)| *k2 == key)
                .map(|(_, km)| {
                    let mut w = ps.clone();
                    xtim_rs::open_port::verify::apply_matrix(&mut w.amps, km, lq);
                    fidelity(&st.amps, &w.amps)
                })
                .fold(0.0, f64::max);
            assert!(1.0 - best < 1e-12, "sampled branch of {ids:?} matches no Kraus branch (F = {best})");
        }
    }
    assert_eq!((cache.len(), scratch.cache.len()), (1, 1), "one structural core for the whole group");
    (evs.len(), affs.len())
}

/// Bare 3-qubit gadget: `T^3` on qubit 0, `T` on qubit 1, `T^2 = S` on qubit 2, X faults between every
/// T layer. One compiled axis then collects several T gates, so X faults before the first and between the
/// last two `T`s of qubit 0 each rotate it once while the fault between them (two T's, folded into its
/// Pauli) flips its sign: composites reach `eta == 2` (a Pauli, `X Z`). Single-layer gadgets (RM15 `T^⊗15`,
/// Steane injection, [[8,3,2]] CCZ) cannot: there the composite rotation is fixed by the total Pauli.
#[test]
fn eta2_fold_and_structural_cache() {
    let n = 6; // data 0..3, oracle references 3..6
    let mut body = Circ::new();
    body.xerr(0.05, &[0, 1, 2]);
    body.g1(G1::T, &[0, 1, 2]);
    body.xerr(0.04, &[0, 2]);
    body.g1(G1::T, &[0, 2]);
    body.xerr(0.03, &[0]);
    body.g1(G1::T, &[0]);
    body.zerr(0.03, &[0, 1]);
    body.dep1(0.02, &[1]);
    let bare = code_block(&[], &[0, 1, 2], false);
    let hosts: Vec<Host> = (0..3).map(|q| Host::bare(n, q)).collect();
    let g = build_gadget(
        "TTT",
        body,
        "S 0 T 0 T 1 S 2",
        InputSide { qubits: vec![0, 1, 2], encoder: Circ::new(), code: bare.clone(), frame: false },
        OutputSide { code: bare, hosts: hosts.clone(), stabs: Vec::new(), contract: Contract::CleanLogical },
        n,
    );
    let m = &g.model;
    let nl = m.file.core.num_lines();
    assert!(m.file.n_in == 0 && nl <= 16, "{nl} lines");
    let subsets: Vec<Vec<usize>> = (1u32..1 << nl).map(|s| (0..nl).filter(|&i| s >> i & 1 == 1).collect()).collect();
    let refs = || {
        let mut c = Circ::new();
        for q in 0..3 {
            c.g1(G1::H, &[q]);
            c.cx(&[(q, q + 3)]);
        }
        let mut phys0 = xtim_rs::FramedSuperposition::computational_zero(n);
        run_ideal(&mut phys0, &c);
        let mut open0 = LogicalState::zero(6);
        open0.apply_circuit(&LogicalCircuit::parse("H 0 CX 0 3 H 1 CX 1 4 H 2 CX 2 5", 6).unwrap(), &(0..6).collect::<Vec<_>>());
        let mut h = hosts.clone();
        h.extend((3..6).map(|q| Host::bare(n, q)));
        (h, open0, phys0)
    };

    // (a) Pure eta == 2 composites (|Od| = 0): production Pauli fast path vs the physical oracle and the
    // exact single Kraus branch.
    let gad = OpenPortGadget::new(m.file.clone(), 1).unwrap();
    let ps = psi(4);
    let lq = [3usize, 0, 2];
    let mut scratch = ShotScratch::for_model(m);
    let mut rng = ShotRng::new(17);
    let pure: Vec<&Vec<usize>> = subsets
        .iter()
        .filter(|ids| {
            let c = m.compose(ids);
            odd_count(&c) == 0 && !eta_even2(&c).is_empty()
        })
        .collect();
    assert!(!pure.is_empty(), "no eta == 2 composite in the T^3 gadget");
    let mut oracle_checked = 0;
    for ids in &pure {
        let c = m.compose(ids);
        let kb = kraus_branches(m, &c).unwrap();
        assert_eq!(kb.len(), 1, "|Od| = 0 must be a single branch: {ids:?}");
        let mut st = ps.clone();
        let (key, odd) = gad.apply_lines_with_scratch(&mut st, &lq, ids, &mut rng, &mut scratch).unwrap();
        assert_eq!((odd, &key), (0, &kb[0].0), "{ids:?}");
        let mut want = ps.clone();
        xtim_rs::open_port::verify::apply_matrix(&mut want.amps, &kb[0].1, &lq);
        assert!(1.0 - fidelity(&st.amps, &want.amps) < 1e-15, "eta == 2 fast path state for {ids:?}");
        if ids.len() <= 4 && oracle_checked < 12 {
            let st = oracle_lines(&g, ids, vec![0, 1, 2], refs());
            assert_eq!((st.keys, st.nonpauli_steps), (1, 1), "{ids:?}");
            oracle_checked += 1;
        }
    }
    assert!(oracle_checked > 0);
    assert_eq!(scratch.cache.len(), 0, "pure eta == 2 shots never build an instrument");

    // (b) Recurring (Od, sigma) with different Ev and different affine parts: pick the odd key with the
    // most distinct Ev sets, one composite per distinct (Ev, affine part).
    let mut groups: BTreeMap<Vec<u8>, BTreeMap<(Vec<usize>, BitMask, u64, u64), &Vec<usize>>> = BTreeMap::new();
    for ids in &subsets {
        let c = m.compose(ids);
        if odd_count(&c) > 0 {
            groups.entry(odd_key(&c)).or_default().entry((eta_even2(&c), c.d.clone(), c.lx, c.lz)).or_insert(ids);
        }
    }
    let n_ev = |g: &BTreeMap<(Vec<usize>, BitMask, u64, u64), &Vec<usize>>| {
        g.keys().map(|k| &k.0).collect::<std::collections::BTreeSet<_>>().len()
    };
    let (gkey, group) = groups.iter().max_by_key(|(_, g)| (n_ev(g), g.len())).unwrap();
    let mut per_ev: BTreeMap<&Vec<usize>, usize> = BTreeMap::new();
    let members: Vec<Vec<usize>> = group
        .iter()
        .filter(|(k, _)| {
            let c = per_ev.entry(&k.0).or_default();
            *c += 1;
            *c <= 4
        })
        .map(|(_, v)| (*v).clone())
        .collect();
    for ids in members.iter().take(6) {
        oracle_lines(&g, ids, vec![0, 1, 2], refs());
    }
    let (n_ev, n_aff) = check_cache_group(m, &lq, &ps, &members);
    println!(
        "METRIC T^3 gadget: {nl} lines, {} pure eta==2 composites; cache group |Od| = {}: {} composites, {n_ev} distinct Ev, {n_aff} distinct affine parts -> 1 core",
        pure.len(),
        gkey.iter().filter(|&&e| e != 0).count(),
        members.len()
    );
    assert!(n_ev >= 2 && n_aff >= 2);
}

/// RM15 `T^⊗15`: an X-type input frame (rotated by the transversal T) plus a rotating fault, with Pauli
/// faults varying the affine part, shares one structural core; the cache beats rebuilding it per shot.
#[test]
fn rm15_cache_parity_and_speedup() {
    let m = rm_model(&rm_t_body(1e-3, true), "T_DAG 0");
    let core = &m.file.core;
    let rot: Vec<usize> = (m.file.n_in..core.num_lines()).filter(|&i| is_rotating(core, i)).collect();
    let pauli: Vec<usize> = (m.file.n_in..core.num_lines()).filter(|&i| !is_rotating(core, i)).collect();
    let ps = psi(2);
    let base = vec![4usize, 7, rot[0]];
    let k0 = odd_key(&m.compose(&base));
    let mut members = vec![base.clone()];
    for &f in pauli.iter().step_by(pauli.len() / 5).take(5) {
        let mut ids = base.clone();
        ids.push(f);
        if odd_key(&m.compose(&ids)) == k0 {
            members.push(ids);
        }
    }
    assert!(members.len() >= 3);
    let (_, n_aff) = check_cache_group(&m, &[1], &ps, &members);
    assert!(n_aff >= 2);

    let od = odd_count(&m.compose(&base));
    let gad = OpenPortGadget::new(m.file.clone(), 1).unwrap();
    let mut rng = ShotRng::new(29);
    let n = scale(4000, 200);
    let mut scratch = ShotScratch::for_model(&m);
    // Best of 3 to stay robust under a loaded parallel test run.
    let (mut cached, mut uncached) = (f64::MAX, f64::MAX);
    for _ in 0..3 {
        let t0 = Instant::now();
        for _ in 0..n {
            let mut st = ps.clone();
            gad.apply_lines_with_scratch(&mut st, &[1], &base, &mut rng, &mut scratch).unwrap();
        }
        cached = cached.min(t0.elapsed().as_secs_f64());
        let t0 = Instant::now();
        for _ in 0..n {
            let mut st = ps.clone();
            let inst = m.instrument(&m.compose(&base)).unwrap();
            m.file.port.ideal.apply(&mut st.amps, &[1]);
            let proj = inst.project_all(&st.amps, &[1]);
            let nu = inst.sample_nu(&proj, &mut rng);
            inst.apply_branch(&nu, &proj, &mut st.amps, &[1]).unwrap();
        }
        uncached = uncached.min(t0.elapsed().as_secs_f64());
    }
    println!(
        "METRIC rm15 X-frame + rotating fault (|Od| = {od}): cached {:.2} us/shot, uncached {:.2} us/shot ({:.1}x)",
        cached * 1e6 / n as f64,
        uncached * 1e6 / n as f64,
        uncached / cached
    );
    assert_eq!(scratch.cache.len(), 1);
    if !cfg!(debug_assertions) {
        assert!(uncached > cached, "the structural cache must not be slower than rebuilding");
    }
}

/// One `ShotScratch` reused across composites of different `(|Od|, rho, t)` (incl. `t = 0` rotating and pure
/// Pauli shots), two state sizes / qubit layouts and cache capacities `0`, `1` (evict on every miss) and the
/// default is bit-identical to a fresh scratch per shot, and every sampled branch is an exact Kraus branch.
#[test]
fn shot_scratch_reuse_across_shapes_layouts_and_cache_caps() {
    let mut shapes_seen = std::collections::BTreeSet::new();
    for (name, m) in [
        ("[[8,3,2]] CCZ", c832_ccz_model()),
        ("Steane T", steane_t_model(1e-3, 2e-3)),
        ("RM15 T^15", rm_model(&rm_t_body(1e-3, true), "T_DAG 0")),
    ] {
        let core = &m.file.core;
        let nl = core.num_lines();
        let rot: Vec<usize> = (m.file.n_in..nl).filter(|&i| is_rotating(core, i)).collect();
        let mut by_shape: BTreeMap<(usize, usize, usize), Vec<usize>> = BTreeMap::new();
        by_shape.insert((0, 0, 0), vec![]);
        for trial in 0..600u64 {
            let mut ids: Vec<usize> = (0..1 + trial % 5).map(|j| rot[hash2(trial, j as usize) as usize % rot.len()]).collect();
            if trial % 3 == 0 {
                ids.push(hash2(trial, 99) as usize % nl); // any line, incl. input / Pauli lines
            }
            let Ok(inst) = m.instrument(&m.compose(&ids)) else { continue };
            by_shape.entry((inst.m(), inst.rho(), inst.core.gens.len())).or_insert(ids);
        }
        let shapes: Vec<((usize, usize, usize), Vec<usize>)> = by_shape.into_iter().collect();
        let kraus: Vec<_> = shapes.iter().map(|(_, ids)| kraus_branches(&m, &m.compose(ids)).unwrap()).collect();
        let k = m.k;
        // Identity layout on k qubits, scrambled layout on k + 2 qubits.
        let layouts: [(usize, Vec<usize>); 2] = [
            (k, (0..k).collect()),
            (k + 2, (0..k).map(|j| if j % 2 == 0 { k + 1 - j } else { j }).collect()),
        ];
        let gad = OpenPortGadget::new(m.file.clone(), 1).unwrap();
        for cap in [0usize, 1, 256] {
            let mut shared = ShotScratch::for_model(&m);
            shared.cache = InstrumentCache::new(cap);
            for step in 0..4 * shapes.len() {
                let si = (step * 7 + step / shapes.len()) % shapes.len();
                let ids = &shapes[si].1;
                let (ns, lq) = &layouts[step % 2];
                let ps = psi(*ns);
                let (mut a, mut b) = (ps.clone(), ps.clone());
                let seed = (cap * 1000 + step) as u64;
                let ka = gad.apply_lines_with_scratch(&mut a, lq, ids, &mut ShotRng::new(seed), &mut shared).unwrap();
                let mut fresh = ShotScratch::for_model(&m);
                let kb = gad.apply_lines_with_scratch(&mut b, lq, ids, &mut ShotRng::new(seed), &mut fresh).unwrap();
                assert_eq!(ka, kb, "{name} cap {cap} {ids:?}");
                assert!(a.amps == b.amps, "{name} cap {cap} {ids:?}: reused scratch changed the state");
                assert_eq!(ka.1, shapes[si].0 .0);
                let best = kraus[si]
                    .iter()
                    .filter(|(kk, _)| *kk == ka.0)
                    .map(|(_, km)| {
                        let mut w = ps.clone();
                        xtim_rs::open_port::verify::apply_matrix(&mut w.amps, km, lq);
                        fidelity(&a.amps, &w.amps)
                    })
                    .fold(0.0, f64::max);
                assert!(1.0 - best < 1e-12, "{name} {ids:?}: sampled branch matches no Kraus branch (F = {best})");
                assert!(shared.cache.len() <= cap, "{name}: cache exceeds cap {cap}");
            }
        }
        let max_t = shapes.iter().map(|s| s.0 .2).max().unwrap();
        println!("METRIC scratch reuse {name}: {} shapes (|Od|, rho, t), max t = {max_t}", shapes.len());
        shapes_seen.extend(shapes.iter().map(|s| s.0));
    }
    assert!(shapes_seen.iter().any(|s| s.0 > 0 && s.2 == 0), "a rotating t = 0 shape");
    assert!(shapes_seen.iter().any(|s| s.2 >= 1), "a t >= 1 shape");
    assert!(shapes_seen.len() >= 6, "{shapes_seen:?}");
}

// ============================================================================
// 3. Matrix-free single_fault_table vs dense Kraus branches + Pauli decomposition
// ============================================================================

/// Every Hermitian Pauli on `k` qubits with its dense matrix.
fn all_paulis(k: usize) -> Vec<(LPauli, CMatrix)> {
    let n = 1u64 << k;
    (0..n * n).map(|i| LPauli::hermitian(i / n, i % n)).map(|p| (p, lpauli_matrix(&p, k))).collect()
}

/// Returns `(error lines, rotating branches, non-Pauli branches, same-line duplicate signatures)`.
fn check_fault_table(label: &str, m: &OpenPortModel) -> (usize, usize, usize, usize) {
    let k = m.k;
    let dim = 1usize << k;
    let vdag = circuit_matrix(&m.file.port.ideal, k).adjoint();
    let paulis = all_paulis(k);
    let t0 = m.single_fault_table(false).unwrap();
    let t1 = m.single_fault_table(true).unwrap();
    let core = &m.file.core;
    let (mut i0, mut i1) = (0usize, 0usize);
    let (mut lines, mut rot, mut nonpauli, mut dups) = (0, 0, 0, 0);
    let xz = |p: &LPauli| (p.x, p.z);
    for line in m.file.n_in..core.num_lines() {
        let p = core.p[line];
        if !(p > 0.0) {
            continue;
        }
        lines += 1;
        let mut seen = std::collections::HashSet::new();
        for (key, kv) in kraus_branches(m, &m.compose(&[line])).unwrap() {
            let mm = kv.mul(&vdag);
            let w_tot = mm.adjoint().mul(&mm).trace().re / dim as f64;
            let comps: Vec<(f64, LPauli)> = paulis
                .iter()
                .filter_map(|(q, qm)| {
                    let w = qm.adjoint().mul(&mm).trace().scale(1.0 / dim as f64).norm_sqr();
                    (w > 1e-24).then_some((w, *q))
                })
                .collect();
            assert!((comps.iter().map(|c| c.0).sum::<f64>() - w_tot).abs() < 1e-12, "{label}: Parseval");
            let e0 = &t0[i0];
            i0 += 1;
            assert_eq!((e0.line, &e0.detectors, &e0.syndrome), (line, &key.detectors, &key.syndrome), "{label}");
            assert!((e0.prob - p * w_tot).abs() <= 1e-12 * p, "{label} line {line}: prob {} vs {}", e0.prob, p * w_tot);
            assert_eq!(e0.is_rotating, is_rotating(core, line) && e0.is_rotating, "{label}");
            rot += usize::from(e0.is_rotating);
            if comps.len() == 1 {
                assert_eq!(e0.logical.map(|l| xz(&l)), Some(xz(&comps[0].1)), "{label} line {line}: logical");
                let e1 = &t1[i1];
                i1 += 1;
                assert_eq!((e1.line, e1.logical.map(|l| xz(&l)), &e1.detectors), (line, Some(xz(&comps[0].1)), &key.detectors));
                assert!((e1.prob - e0.prob).abs() <= 1e-15 * p);
                dups += usize::from(!seen.insert((key.clone(), xz(&comps[0].1))));
            } else {
                nonpauli += 1;
                assert!(e0.logical.is_none(), "{label} line {line}: non-Pauli branch reported as Pauli");
                let mut got: Vec<(u64, u64, f64)> = t1[i1..i1 + comps.len()]
                    .iter()
                    .map(|e| {
                        assert_eq!((e.line, &e.detectors, &e.syndrome), (line, &key.detectors, &key.syndrome));
                        let l = e.logical.expect("twirled component is a Pauli");
                        (l.x, l.z, e.prob)
                    })
                    .collect();
                i1 += comps.len();
                got.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
                let mut want: Vec<(u64, u64, f64)> = comps.iter().map(|(w, q)| (q.x, q.z, p * w)).collect();
                want.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
                for (a, b) in got.iter().zip(&want) {
                    assert_eq!((a.0, a.1), (b.0, b.1), "{label} line {line}: twirl support");
                    assert!((a.2 - b.2).abs() <= 1e-12 * p, "{label} line {line}: twirl weight {} vs {}", a.2, b.2);
                }
                for (_, q) in &comps {
                    dups += usize::from(!seen.insert((key.clone(), xz(q))));
                }
            }
        }
    }
    assert_eq!((i0, i1), (t0.len(), t1.len()), "{label}: table has extra entries");
    println!(
        "METRIC single_fault_table {label}: {lines} lines, {} / {} entries (plain / twirled), {rot} rotating, \
         {nonpauli} non-Pauli branches, {dups} same-line duplicate signatures",
        t0.len(),
        t1.len()
    );
    (lines, rot, nonpauli, dups)
}

const C832_ENC: &str = "H 7\nCX 6 0 6 2 6 4\nCX 5 0 5 1 5 4\nCX 3 0 3 1 3 2\nCX 7 0 7 1 7 2 7 3 7 4 7 5 7 6\n";
const C832_STABS: [&str; 5] =
    ["X0*X1*X2*X3*X4*X5*X6*X7", "Z0*Z1*Z2*Z3", "Z0*Z1*Z4*Z5", "Z0*Z2*Z4*Z6", "Z0*Z1*Z2*Z3*Z4*Z5*Z6*Z7"];

fn steane() -> CssCode {
    let xs = vec![mask(&[3, 4, 5, 6]), mask(&[1, 2, 5, 6]), mask(&[0, 2, 4, 6])];
    let c = CssCode { n: 7, zs: xs.clone(), xs, lx: mask(&[2, 4, 5]), lz: mask(&[2, 4, 5]) };
    c.check();
    c
}

/// Teleported T on Steane (noisy injection before T, transversal CX, flagged rounds, readout noise).
fn steane_t_model(p: f64, p_inj: f64) -> OpenPortModel {
    let (d, mg) = (Block::new(steane(), (0..7).collect()), Block::new(steane(), (9..16).collect()));
    let q = mg.encoder_input();
    let mut b = Circ::new();
    b.g1n(G1::H, &[q], p_inj);
    b.g1n(G1::T, &[q], p_inj);
    css_encoder(&mut b, &mg, p_inj);
    let pairs: Vec<(usize, usize)> = (0..7).map(|j| (d.q(j), mg.q(j))).collect();
    b.cxn(&pairs, p);
    flagged_round(&mut b, &d, 7, 8, p);
    flagged_round(&mut b, &mg, 7, 8, p);
    b.xerr(p, &mg.qubits);
    let mut enc = Circ::new();
    css_encoder(&mut enc, &d, 0.0);
    let input = InputSide { qubits: vec![d.encoder_input(), q], encoder: enc, code: code_block(&[&d], &[q], true), frame: true };
    model_of(&spec_of(&b, "H 1 T 1 CX 0 1", &input, code_block(&[&d, &mg], &[], false), Contract::PauliFrame))
}

fn c832_ccz_model() -> OpenPortModel {
    let extraction: String = C832_STABS.iter().map(|s| format!("MPP {s}\nDETECTOR rec[-1]\n")).collect();
    let body = format!(
        "X_ERROR(0.06) 0 3 5\nDEPOLARIZE1(0.04) 1 6\nT 0 3 5 6\nT_DAG 1 2 4 7\nZ_ERROR(0.05) 2\n{extraction}X_ERROR(0.03) 4\n"
    );
    let spec = OpenPortSpec {
        k: 3,
        body,
        ideal: LogicalCircuit::parse("CCZ 0 1 2", 3).unwrap(),
        input_qubits: vec![6, 5, 3],
        input_encoder: C832_ENC.to_string(),
        input_code: None,
        input_frame: false,
        output_code: CodeBlock::new(
            &["X0*X2*X4*X6", "X0*X1*X4*X5", "X0*X1*X2*X3"],
            &["Z6*Z7", "Z5*Z7", "Z3*Z7"],
            &C832_STABS,
            &[],
        ),
        contract: Contract::PauliFrame,
    };
    model_of(&spec)
}

#[test]
fn single_fault_table_matches_dense_kraus() {
    // Genuinely non-Pauli single branch: X before a bare T is K = T X T^dag = (X + Y)/sqrt2 (up to phase).
    let bare = model_of(&OpenPortSpec::bare("X_ERROR(0.1) 0\nT 0\n", "T 0", &[0]).unwrap());
    let (_, _, np, _) = check_fault_table("bare T (X before T)", &bare);
    assert_eq!(np, 1);
    let t0 = bare.single_fault_table(false).unwrap();
    let t1 = bare.single_fault_table(true).unwrap();
    assert_eq!((t0.len(), t0[0].logical, t0[0].is_rotating), (1, None, true));
    assert!((t0[0].prob - 0.1).abs() < 1e-15);
    let mut tw: Vec<(u64, u64, f64)> = t1.iter().map(|e| (e.logical.unwrap().x, e.logical.unwrap().z, e.prob)).collect();
    tw.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
    assert_eq!(tw.iter().map(|t| (t.0, t.1)).collect::<Vec<_>>(), vec![(1, 0), (1, 1)], "twirl = {{X, Y}}");
    assert!(tw.iter().all(|t| (t.2 - 0.05).abs() < 1e-15), "exact twirl weights p/2: {tw:?}");

    let (_, r, _, _) = check_fault_table("Steane teleported T", &steane_t_model(1e-3, 2e-3));
    assert!(r > 0);
    let (_, r, _, _) = check_fault_table("[[8,3,2]] CCZ", &c832_ccz_model());
    assert!(r > 0);
    let (_, r, np, _) = check_fault_table("RM15 T^15", &rm_model(&rm_t_body(1e-3, true), "T_DAG 0"));
    assert!(r > 0 && np == 0, "RM15 extraction collapses every rotating branch to a logical Pauli");
}

// ============================================================================
// 4. Stitched WindowDem vs monolithic Stim compiles (rotated surface code d = 3), sliding windows,
//    RM15 seams, refusal diagnostics
// ============================================================================

/// Window layout: data 0..9, resource 9..18, ancillas 18..26, Bell references 26 (data), 27 (resource).
const WREF: [usize; 2] = [26, 27];

fn wblock(flip: bool) -> Block {
    let c = rsc(3);
    Block::new(if flip { flipped(&c) } else { c }, (0..9).collect())
}

fn wres() -> Block {
    Block::new(rsc(3), (9..18).collect())
}

/// Transversal H relabels stabilizers: flipped-layout stabilizer `i` is input stabilizer `sigma(i)`
/// (`rsc(3)` has 4 X then 4 Z stabilizers).
fn sigma(i: usize) -> usize {
    (i + 4) % 8
}

#[derive(Clone, Copy, Debug)]
enum WG {
    /// `n` rounds on the data block (`true` = flipped layout).
    Qec(bool, usize),
    /// Noisy transversal H, then `n` rounds in the flipped layout (`n = 0`: bare pass-through).
    H(usize),
    /// Front half of T teleportation on (data, resource): noiseless `H T` on the resource input and
    /// noiseless resource encoding, noisy transversal CX data -> resource, 2 rounds per block, idle noise
    /// on the resource. The resource block is destroyed at the seam.
    Tele,
}

/// Append gadget `g` to `c`. `prev[i]`: records the first round of input stabilizer `i` XORs (empty when
/// compiled standalone: raw time-boundary detectors). Returns, per output data stabilizer, the records
/// the next first round XORs. `t = false` drops the noiseless T for the Clifford monolithic reference (it
/// precedes every fault location on the resource, so the Pauli DEM is unchanged).
fn wbody(c: &mut Circ, g: WG, p: f64, prev: &[Vec<usize>], t: bool) -> Vec<Vec<usize>> {
    let anc: Vec<usize> = (18..26).collect();
    let get = |i: usize| prev.get(i).cloned().unwrap_or_default();
    let recs = |r: Vec<usize>| r.into_iter().map(|x| vec![x]).collect::<Vec<_>>();
    match g {
        WG::Qec(f, n) => recs(rounds(c, &wblock(f), &anc, p, n, prev)),
        WG::H(n) => {
            c.g1n(G1::H, &wblock(false).qubits, p);
            let pv: Vec<Vec<usize>> = (0..8).map(|i| get(sigma(i))).collect();
            if n == 0 {
                pv
            } else {
                recs(rounds(c, &wblock(true), &anc, p, n, &pv))
            }
        }
        WG::Tele => {
            let (d, r) = (wblock(false), wres());
            let q = r.encoder_input();
            c.g1(G1::H, &[q]);
            if t {
                c.g1(G1::T, &[q]);
            }
            css_encoder(c, &r, 0.0);
            c.cxn(&(0..9).map(|j| (d.q(j), r.q(j))).collect::<Vec<_>>(), p);
            let last = rounds(c, &d, &anc, p, 2, prev);
            // Through the CX, resource Z stabilizer i reads data Z stabilizer i's input value.
            let nx = r.code.xs.len();
            let rp: Vec<Vec<usize>> = (0..r.n_stabs()).map(|i| if i >= nx { get(i) } else { Vec::new() }).collect();
            rounds(c, &r, &anc, p, 2, &rp);
            c.xerr(p, &r.qubits);
            recs(last)
        }
    }
}

/// Standalone `pauli_frame` gadget of `g` (input: data block with destabilizer frame [+ bare resource]).
fn wmodel(g: WG, p: f64) -> OpenPortModel {
    let mut body = Circ::new();
    wbody(&mut body, g, p, &[], true);
    let din = wblock(matches!(g, WG::Qec(true, _)));
    let mut encoder = Circ::new();
    css_encoder(&mut encoder, &din, 0.0);
    let rq = wres().encoder_input();
    let (extra, out, ideal) = match g {
        WG::Qec(f, _) => (vec![], code_block(&[&wblock(f)], &[], false), "I"),
        WG::H(_) => (vec![], code_block(&[&wblock(true)], &[], false), "H 0"),
        WG::Tele => (vec![rq], code_block(&[&din, &wres()], &[], false), "H 1 T 1 CX 0 1"),
    };
    let mut qubits = vec![din.encoder_input()];
    qubits.extend(&extra);
    let input = InputSide { qubits, encoder, code: code_block(&[&din], &extra, true), frame: true };
    model_of(&spec_of(&body, ideal, &input, out, Contract::PauliFrame))
}

fn merge_into<K: Ord>(m: &mut BTreeMap<K, f64>, k: K, p: f64) {
    m.entry(k).and_modify(|a| *a = xor_prob(*a, p)).or_insert(p);
}

/// `error(p) D.. L..` lines of a DEM, xor-merged by `(detectors, observables)`.
fn dem_edges(text: &str) -> BTreeMap<(BitMask, BitMask), f64> {
    let mut m = BTreeMap::new();
    for l in text.lines().map(str::trim).filter(|l| l.starts_with("error(")) {
        let close = l.find(')').unwrap();
        let p: f64 = l[6..close].parse().unwrap();
        let (mut d, mut o) = (BitMask::ZERO, BitMask::ZERO);
        for t in l[close + 1..].split_whitespace() {
            let i: usize = t[1..].parse().unwrap_or_else(|_| panic!("unexpected DEM token {t}"));
            match &t[..1] {
                "D" => d.flip(i),
                "L" => o.flip(i),
                _ => panic!("unexpected DEM token {t}"),
            }
        }
        if !(d.is_zero() && o.is_zero()) {
            merge_into(&mut m, (d, o), p);
        }
    }
    m
}

/// Monolithic physical circuit of a chain, compiled by the `xdem 1` Stim compiler: Bell pairs of every
/// logical input with its reference, noiseless data encoding, every body with cross-seam detectors, `V*`
/// on the references, then `L{2j}` = `X_L,j X_ref,j`, `L{2j+1}` = `Z_L,j Z_ref,j` and `L{2k+i}` = final
/// data stabilizer `i`. Returns the edge map and the detector count.
fn monolithic(chain: &[WG], p: f64, k: usize, v_conj: &str) -> (BTreeMap<(BitMask, BitMask), f64>, usize) {
    let d0 = wblock(false);
    let ins = [d0.encoder_input(), wres().encoder_input()];
    let mut c = Circ::new();
    for j in 0..k {
        c.g1(G1::H, &[ins[j]]);
        c.cx(&[(ins[j], WREF[j])]);
    }
    css_encoder(&mut c, &d0, 0.0);
    let (mut prev, mut flip) = (Vec::new(), false);
    for &g in chain {
        prev = wbody(&mut c, g, p, &prev, false);
        flip ^= matches!(g, WG::H(_));
    }
    let fin = wblock(flip);
    let hosts = [(fin.lx_str(), fin.lz_str()), (wres().lx_str(), wres().lz_str())];
    let mut obs: Vec<String> = Vec::new();
    for j in 0..k {
        obs.push(format!("{}*X{}", hosts[j].0, WREF[j]));
        obs.push(format!("{}*Z{}", hosts[j].1, WREF[j]));
    }
    obs.extend(fin.stab_strs());
    let mut s = c.to_stim();
    s.push_str(v_conj);
    for (i, o) in obs.iter().enumerate() {
        s.push_str(&format!("MPP {o}\nOBSERVABLE_INCLUDE({i}) rec[-1]\n"));
    }
    let res = compile_stim_to_xdem(&s, CompileOptions::default()).unwrap();
    assert!(!res.extended, "the Clifford monolithic reference must compile to a plain DEM");
    (dem_edges(&res.text), res.file.d)
}

/// Window hyperedges as `(detectors, observables)` with `L{2j}` / `L{2j+1}` Bell flips and `L{2k+i}` the
/// residual output syndrome `i`.
fn window_edges(w: &WindowDem, k: usize) -> BTreeMap<(BitMask, BitMask), f64> {
    let mut m = BTreeMap::new();
    for (p, d, s, lk) in w.merged_edges() {
        let (lx, lz) = lk.expect("Clifford window: every edge pushes to the end");
        let mut o = bm(s.iter_ones().map(|i| 2 * k + i));
        for j in (0..k).filter(|&j| lx >> j & 1 == 1) {
            o.flip(2 * j);
        }
        for j in (0..k).filter(|&j| lz >> j & 1 == 1) {
            o.flip(2 * j + 1);
        }
        merge_into(&mut m, (d, o), p);
    }
    m
}

fn assert_same_edges(label: &str, a: &BTreeMap<(BitMask, BitMask), f64>, b: &BTreeMap<(BitMask, BitMask), f64>) -> f64 {
    let keys: std::collections::BTreeSet<&(BitMask, BitMask)> = a.keys().chain(b.keys()).collect();
    let mut worst = 0.0f64;
    for k in keys {
        let (x, y) = (a.get(k).copied().unwrap_or(0.0), b.get(k).copied().unwrap_or(0.0));
        assert!((x - y).abs() < 1e-12, "{label}: edge {k:?}: window {x} vs monolithic {y}");
        worst = worst.max((x - y).abs());
    }
    worst
}

#[test]
fn window_dem_matches_monolithic_compile() {
    let p = 2e-3;
    let uni = |r: usize| Some(SeamSpec::uniform_rounds(8, r));
    // Teleport seam: data syndromes routed (m_last = D_i ^ D_{8+i}), resource syndromes destroyed.
    let tele = SeamSpec::custom(
        (0..16).map(|i| (i < 8).then_some(i)).collect(),
        (0..16).map(|i| if i < 8 { bm([i, 8 + i]) } else { BitMask::ZERO }).collect(),
    );
    type Chain = (&'static str, Vec<(WG, Vec<usize>, Option<SeamSpec>)>, usize, &'static str);
    let chains: Vec<Chain> = vec![
        (
            "QEC -> H -> QEC -> QEC",
            vec![(WG::Qec(false, 3), vec![0], uni(3)), (WG::H(2), vec![0], uni(2)), (WG::Qec(true, 3), vec![0], uni(3)), (WG::Qec(true, 3), vec![0], None)],
            1,
            "H 26\n",
        ),
        (
            "QEC -> bare H -> QEC -> QEC",
            vec![
                (WG::Qec(false, 3), vec![0], uni(3)),
                (WG::H(0), vec![0], Some(SeamSpec::passthrough(8))),
                (WG::Qec(true, 3), vec![0], uni(3)),
                (WG::Qec(true, 3), vec![0], None),
            ],
            1,
            "H 26\n",
        ),
        (
            "QEC -> T teleport -> QEC",
            vec![(WG::Qec(false, 3), vec![0], uni(3)), (WG::Tele, vec![0, 1], Some(tele)), (WG::Qec(false, 3), vec![0], None)],
            2,
            "H 27\nCX 26 27\n",
        ),
    ];
    for (name, steps, k, v_conj) in chains {
        let models: Vec<OpenPortModel> = steps.iter().map(|s| wmodel(s.0, p)).collect();
        let ws: Vec<WindowStep> = steps
            .iter()
            .zip(&models)
            .map(|(s, m)| WindowStep { model: m, qubits: s.1.clone(), seam: s.2.clone() })
            .collect();
        let w = WindowDem::build(&ws).unwrap();
        let (mono, mono_d) = monolithic(&steps.iter().map(|s| s.0).collect::<Vec<_>>(), p, k, v_conj);
        assert_eq!((w.total_detectors, w.num_qubits), (mono_d, k), "{name}");
        let win = window_edges(&w, k);
        let dp = assert_same_edges(name, &win, &mono);
        // Stim DEM export (syndrome observables dropped) vs the monolithic DEM with them dropped.
        let dem = dem_edges(&w.to_dem_text(false).unwrap());
        let mut mono_l = BTreeMap::new();
        for ((d, o), &q) in &mono {
            let o2 = bits_below(o, 2 * k);
            if !(d.is_zero() && o2.is_zero()) {
                merge_into(&mut mono_l, (d.clone(), o2), q);
            }
        }
        let dp2 = assert_same_edges(&format!("{name} (to_dem_text)"), &dem, &mono_l);
        println!(
            "METRIC window {name}: {} detectors, {} branches -> {} hyperedges == monolithic Stim compile (max |dp| {:.1e}, DEM text {:.1e})",
            w.total_detectors,
            w.edges.len(),
            win.len(),
            dp,
            dp2
        );
    }
}

/// Noisy `run_fast` shots through `QEC -> H -> QEC -> QEC`: the stitched detectors, carried frame and
/// logical state equal the XOR of the fired window edges; overlapping windows W1 = steps 0..3 (prefix) and
/// W2 = steps 1..4 (prior handed off from step 0's last round) agree with the full window.
#[test]
fn sliding_windows_on_noisy_shots() {
    let p = 4e-3;
    let gs = [WG::Qec(false, 3), WG::H(2), WG::Qec(true, 3), WG::Qec(true, 3)];
    let seams = [3, 2, 3].map(|r| SeamSpec::uniform_rounds(8, r));
    let models: Vec<OpenPortModel> = gs.iter().map(|&g| wmodel(g, p)).collect();
    let window = |a: usize, b: usize| {
        let steps: Vec<WindowStep> = (a..b)
            .map(|s| WindowStep { model: &models[s], qubits: vec![0], seam: (s + 1 < b).then(|| seams[s].clone()) })
            .collect();
        WindowDem::build(&steps).unwrap()
    };
    let (full, w1, w2) = (window(0, 4), window(0, 3), window(1, 4));
    let edge: HashMap<(usize, usize), _> = full.edges.iter().map(|e| ((e.source_step, e.source_line), e)).collect();
    assert_eq!(edge.len(), full.edges.len(), "Clifford chain: one branch per line");
    let mut gads: Vec<OpenPortGadget> =
        models.iter().enumerate().map(|(s, m)| OpenPortGadget::new(m.file.clone(), 100 + s as u64).unwrap()).collect();
    let ps = psi(1);
    let mut ideal = ps.clone();
    ideal.apply_circuit(&LogicalCircuit::parse("H 0", 1).unwrap(), &[0]);
    let n = scale(3000, 300);
    let (mut fired, mut nontrivial) = (0usize, 0usize);
    for shot in 0..n {
        let mut runner = Runner::new(ps.clone(), hash2(7, shot));
        let mut raw = Vec::new();
        let (mut want_d, mut want_s, mut want_l) = (BitMask::ZERO, BitMask::ZERO, (0u64, 0u64));
        for (s, g) in gads.iter_mut().enumerate() {
            let key = runner.run_fast(g, &[0], &mut |_: &OutcomeKey| Correction::default()).unwrap();
            for id in g.last_fired().iter().filter(|&&id| id >= models[s].file.n_in) {
                let e = edge[&(s, *id)];
                want_d ^= &e.detectors;
                want_s ^= &e.syn_out;
                let (x, z) = e.logical_out.unwrap().bell_flips();
                want_l = (want_l.0 ^ x, want_l.1 ^ z);
                fired += 1;
            }
            raw.push(key.detectors);
        }
        let r: Vec<&BitMask> = raw.iter().collect();
        let got = full.transform_detectors(&r).unwrap();
        assert_eq!(got, want_d, "shot {shot}: stitched detectors != XOR of the fired window edges");
        assert_eq!(runner.frame, want_s, "shot {shot}: carried frame != XOR of syn_out");
        let mut st = ideal.clone();
        st.apply_pauli(&LPauli::from_bell_flips(want_l.0, want_l.1), &[0]);
        assert!(1.0 - runner.state.fidelity(&st.amps) < 1e-12, "shot {shot}: logical state");
        assert_eq!(w1.transform_detectors(&r[..3]).unwrap(), bits_below(&got, full.det_offsets[3]), "shot {shot}: W1");
        let prior = bm((0..8).filter(|&i| raw[0].parity_and(&seams[0].last_round_detectors[i])));
        assert_eq!(
            w2.transform_detectors_with_prior(&r[1..], &prior).unwrap(),
            shifted_down(&got, full.det_offsets[1]),
            "shot {shot}: W2 with the step-0 prior"
        );
        nontrivial += usize::from(!got.is_zero());
    }
    println!("METRIC sliding windows: {n} shots, {fired} fired faults, {nontrivial} shots with stitched detection events");
    assert!(fired > 0 && nontrivial > 0);
}

/// RM15 seams: Z-type frames (X-stabilizer syndromes) cross `T^⊗15`, X-type frames must commit first.
#[test]
fn rm15_window_seams_and_refusals() {
    let p = 1e-3;
    let (qec, t15) = (rm_model(&rm_qec_body(p), "I"), rm_model(&rm_t_body(p, true), "T_DAG 0"));
    let last: Vec<BitMask> = (0..14).map(|i| bm([2 * i])).collect();
    let pair = |seam: SeamSpec| {
        WindowDem::build(&[
            WindowStep { model: &qec, qubits: vec![0], seam: Some(seam) },
            WindowStep { model: &t15, qubits: vec![0], seam: None },
        ])
    };
    let w = pair(SeamSpec::custom((0..14).map(|i| (i < 4).then_some(i)).collect(), last.clone())).unwrap();
    assert!(w.edges.iter().any(|e| e.source_step == 0 && e.logical_out.is_none()), "X_L before T_DAG is unpushable");
    let err = w.to_dem_text(false).unwrap_err().to_string();
    assert!(err.contains("cannot be pushed past a non-Clifford gate"), "{err}");
    assert!(w.to_dem_text(true).unwrap().lines().count() > 0);
    let err = pair(SeamSpec::custom((0..14).map(Some).collect(), last)).unwrap_err().to_string();
    assert!(
        err.contains("rotated by a non-Clifford gate") && err.contains("commit the decoder window before step 1"),
        "{err}"
    );
    // Sliding-window handoff into T^⊗15.
    let wt = WindowDem::build(&[WindowStep { model: &t15, qubits: vec![0], seam: None }]).unwrap();
    let zero = BitMask::ZERO;
    assert!(!wt.transform_detectors_with_prior(&[&zero], &bm([0])).unwrap().is_zero());
    let err = wt.transform_detectors_with_prior(&[&zero], &bm([4])).unwrap_err().to_string();
    assert!(err.contains("prior frame bit 4") && err.contains("rotated by a non-Clifford gate"), "{err}");
    let err = wt.transform_detectors_with_prior(&[&zero], &bm([14])).unwrap_err().to_string();
    assert!(err.contains("out of range"), "{err}");
}

/// Clifford `pauli_frame` gadget with 70 frame syndromes routed to observables in reverse
/// (`syndrome i -> L{71 - i}`: column order != syndrome order across the 64-bit word boundary).
/// Frame line `j` flips syndrome `j` (+ `D{j}` for `j < 4`); frames 0 / 69 also carry logical Z / X.
/// `even_rot_axis` adds an identity-image axis with `rot +Q0 late +Q0` (`eta = 2`, `odd = 0`) on
/// every line: the exact same physics, forced through the rotating-line `Composite` + `fold_even_axes`
/// path instead of the fast `!line_rotates` path.
fn reversed_frame_model(even_rot_axis: bool) -> OpenPortModel {
    let (n_s, d) = (70usize, 4usize);
    let col = |i: usize| 2 + (n_s - 1 - i);
    let suffix = if even_rot_axis { " rot +Q0 late +Q0" } else { "" };
    let line = |head: String, dets: &[usize], obs: &[usize]| {
        let mut o = obs.to_vec();
        o.sort_unstable();
        let mut s = head;
        dets.iter().for_each(|x| s.push_str(&format!(" D{x}")));
        o.iter().for_each(|x| s.push_str(&format!(" L{x}")));
        s.push_str(suffix);
        s + "\n"
    };
    let errs = [
        line("error(0.01)".into(), &[0], &[col(0), col(69)]),
        line("error(0.02)".into(), &[1, 2], &[]),
        line("error(0.03)".into(), &[], &[0]),
        line("error(0.04)".into(), &[3], &[1, col(65), col(3)]),
        line("error(0)".into(), &[3], &[]),
        line("error(0.05)".into(), &[], &[col(64), col(1), col(66), col(2)]),
    ];
    let mut t = format!(
        "xdem 2 detectors {d} observables {} gauge {} hidden 0 tc {}\nport qubits 1 contract pauli_frame\nbell 0 lx L0 lz L1\n",
        2 + n_s,
        usize::from(even_rot_axis),
        n_s + errs.len()
    );
    (0..n_s).for_each(|i| t.push_str(&format!("syndrome {i} L{}\n", col(i))));
    t.push_str("ideal I\n");
    if even_rot_axis {
        t.push_str("axis Q0 gauge g0\n");
    }
    for j in 0..n_s {
        let mut obs = vec![col(j)];
        obs.extend((j == 0).then_some(0).into_iter().chain((j == n_s - 1).then_some(1)));
        let dets: Vec<usize> = (j < d).then_some(j).into_iter().collect();
        t.push_str(&line(format!("input {j}"), &dets, &obs));
    }
    errs.iter().for_each(|e| t.push_str(e));
    let m = OpenPortModel::new(parse_v2(&t).unwrap_or_else(|e| panic!("{e:?}\n{t}"))).unwrap();
    assert_eq!(m.num_axes(), usize::from(even_rot_axis));
    m
}

/// The non-rotating streaming paths of `single_fault_table` and `WindowDem::build` equal the
/// rotating-line `Composite` + `emit_branch` path bit for bit, including the phase of `logical_out`
/// when syndrome bits spanning two words route to anticommuting frame logicals (folded in ascending
/// syndrome order), across a routed seam with overlapping last-round rules, a terminated seam
/// (`None`), and the last step.
#[test]
fn clifford_streaming_window_matches_table_path() {
    let (fast, slow) = (reversed_frame_model(false), reversed_frame_model(true));
    assert_eq!(fast.single_fault_table(true).unwrap(), slow.single_fault_table(true).unwrap());
    // Seam rules: m_last[0] = D0 ^ D1 -> input 0 (D4); m_last[1] = m_last[2] = D1 -> input 1 (D5) twice.
    let mut last = vec![BitMask::ZERO; 70];
    last[0] = bm([0, 1]);
    last[1] = bm([1]);
    last[2] = bm([1]);
    let seam = SeamSpec::custom((0..70).map(|i| Some(if i == 2 { 1 } else { i })).collect(), last);
    let window = |m: &OpenPortModel| {
        WindowDem::build(&[
            WindowStep { model: m, qubits: vec![0], seam: Some(seam.clone()) },
            WindowStep { model: m, qubits: vec![0], seam: None },
            WindowStep { model: m, qubits: vec![0], seam: None },
        ])
        .unwrap()
    };
    let (wf, ws) = (window(&fast), window(&slow));
    assert_eq!(wf.edges, ws.edges);
    assert_eq!(wf.merged_edges(), ws.merged_edges());
    assert_eq!(wf.to_dem_text(false).unwrap(), ws.to_dem_text(false).unwrap());
    // Step 0's first fault routes syndromes 0 (Z frame) and 69 (X frame): Z * X = iY, not X * Z = -iY.
    let edge = |p: f64| wf.edges.iter().find(|e| e.source_step == 0 && e.prob == p).unwrap();
    let (z, x) = (LPauli::from_bell_flips(1, 0), LPauli::from_bell_flips(0, 1));
    assert_eq!(edge(0.01).logical_out, Some(z.mul(&x)));
    assert_ne!(z.mul(&x), x.mul(&z));
    // Raw {D0, D4}: D0's rule toggles D4 back out.
    assert_eq!(edge(0.01).detectors, bm([0]));
    // Overlapping rules cancel mod 2: D1 -> {D4} ^ {D5} ^ {D5} = {D4}.
    assert_eq!(edge(0.02).detectors, bm([1, 2, 4]));
    // Terminated seam drops step 1's syndromes; the last step reports its own.
    assert!(wf.edges.iter().filter(|e| e.source_step == 1).all(|e| e.syn_out.is_zero()));
    assert!(wf.edges.iter().any(|e| e.source_step == 2 && e.syn_out.highest_bit() == Some(69)));
}

/// The `pauli_frame` refusal names the whole offending axis product and the input frame lines rotating it.
#[test]
fn pauli_frame_refusal_names_product_and_input_line() {
    let text = "xdem 2 detectors 1 observables 3 gauge 2 hidden 0 tc 0\nport qubits 1 contract pauli_frame\n\
                bell 0 lx L0 lz L1\nsyndrome 0 L2\nideal I\naxis Q0 img D0 L2 gauge g0\naxis Q1 img D0 gauge g1\n\
                input 0 rot +Q0\nerror(0.01) rot +Q1\n";
    // The parser reports the refusal as a file error, the compiler as a compile refusal.
    let e = parse_v2(text).unwrap_err();
    assert!(matches!(e, xtim_rs::XtimError::XdemFile(_)), "{e:?}");
    let err = e.to_string();
    assert!(
        err.contains("Q0*Q1") && err.contains("rotated by input frame line(s) 0") && err.contains("flips output syndrome bits"),
        "{err}"
    );
    // Physical instance: noiseless RM15 T^⊗15 on a frame input with no syndrome extraction.
    let spec = spec_of(&rm_t_body(0.0, false), "T_DAG 0", &rm_input(), rm_code(), Contract::PauliFrame);
    let e = compile_open_port(&spec).unwrap_err();
    assert!(matches!(e, xtim_rs::XtimError::Compile { .. }), "{e:?}");
    let err = e.to_string();
    assert!(err.contains("pauli_frame refused") && err.contains("rotated by input frame line(s)"), "{err}");
}

/// `conjugate_pauli` acts on the circuit's support only: relabeling the qubits to {37, 50, 5} of 64 with an
/// off-support factor gives the relabeled dense result.
#[test]
fn conjugate_pauli_is_support_local() {
    let relabel = [37usize, 50, 5];
    let spread = |m: u64| (0..3).fold(0u64, |a, i| a | ((m >> i) & 1) << relabel[i]);
    let off = LPauli::hermitian((1 << 3) | (1 << 63), 1 << 3); // Y_3 X_63
    let lift = |p: LPauli| LPauli { x: spread(p.x) | off.x, z: spread(p.z) | off.z, phase: (p.phase + off.phase) & 3 };
    let paulis = all_paulis(3);
    let (mut some, mut none) = (0, 0);
    for src in ["T 0 T 0", "CH 0 1", "CCX 0 1 2", "CS 0 1 CS 0 1", "H 0 T 0 H 0", "T 0 CX 0 1 T_DAG 1", "CCZ 0 1 2 H 2", "S 0 CH 1 0 T 2"] {
        let c3 = LogicalCircuit::parse(src, 3).unwrap();
        let big: String = src.split_whitespace().map(|t| t.parse::<usize>().map_or(t.to_string(), |q| relabel[q].to_string())).collect::<Vec<_>>().join(" ");
        let c64 = LogicalCircuit::parse(&big, 64).unwrap();
        let v = circuit_matrix(&c3, 3);
        for (p, pm) in &paulis {
            let dense = v.mul(pm).mul(&v.adjoint());
            let got = c3.conjugate_pauli(*p);
            match got {
                Some(g) => {
                    assert!(dense.max_abs_diff(&lpauli_matrix(&g, 3)) < 1e-12, "{src}: {p:?} -> {g:?}");
                    some += 1;
                }
                None => {
                    let best = paulis.iter().map(|(_, q)| q.adjoint().mul(&dense).trace().norm_sqr().sqrt() / 8.0).fold(0.0, f64::max);
                    assert!(best < 1.0 - 1e-9, "{src}: {p:?} conjugates to a Pauli but got None");
                    none += 1;
                }
            }
            assert_eq!(c64.conjugate_pauli(lift(*p)), got.map(lift), "{src} relabeled: {p:?}");
        }
    }
    assert!(some > 0 && none > 0);
}

/// Regression: pushing a window edge through a non-Clifford step on logical qubit 19 is support-local
/// (previously dense in `2^num_qubits`).
#[test]
fn window_push_through_tt_on_qubit_19() {
    let a = model_of(&OpenPortSpec::bare("X_ERROR(0.1) 0\n", "I", &[0]).unwrap());
    let b = model_of(&OpenPortSpec::bare("T 0\nT 0\n", "T 0 T 0", &[0]).unwrap());
    let t0 = Instant::now();
    let w = WindowDem::build(&[
        WindowStep { model: &a, qubits: vec![19], seam: None },
        WindowStep { model: &b, qubits: vec![19], seam: None },
    ])
    .unwrap();
    let dt = t0.elapsed().as_secs_f64();
    assert_eq!(w.num_qubits, 20);
    assert_eq!(w.edges.len(), 1);
    assert_eq!(w.edges[0].logical_out.map(|l| l.bell_flips()), Some(LPauli::hermitian(1 << 19, 1 << 19).bell_flips()), "S X S^dag = Y");
    assert_eq!(w.to_dem_text(false).unwrap().trim(), "error(0.1) L38 L39");
    println!("METRIC window push on qubit 19 of 20: build {:.2} ms", dt * 1e3);
    assert!(dt < 1.0);
}

// ============================================================================
// Phase-4 scale audit regressions
// ============================================================================

/// Regression: one `ShotScratch` reused across DIFFERENT models (inline `[[8,3,2]]` CCZ, a wide
/// `d = n_s = 136` Pauli model with `num_axes = 0`, and the CCZ with axis 0's sign flipped, which shares
/// every odd-axis `InstrumentCache` key but not the cores) is bit-identical (outcome, state, RNG
/// consumption) to a fresh per-model scratch. Previously the flipped model was served stale cores.
#[test]
fn shot_scratch_reuse_across_models_is_bit_identical() {
    let a = c832_ccz_model();
    let flipped = {
        let mut f = a.file.clone();
        f.core.axes[0].b ^= 1;
        OpenPortModel::new(f).unwrap()
    };
    let (mut same_key, mut diff_core) = (0, 0);
    for i in 0..a.file.core.num_lines() {
        let ids = [0, i];
        let (ca, cb) = (a.compose(&ids), flipped.compose(&ids));
        assert_eq!(odd_key(&ca), odd_key(&cb));
        if odd_count(&ca) > 0 {
            same_key += 1;
            let (ia, ib) = (a.instrument(&ca).unwrap(), flipped.instrument(&cb).unwrap());
            diff_core += usize::from(format!("{:?}", ia.core) != format!("{:?}", ib.core));
        }
    }
    assert!(same_key > 0 && diff_core > 0, "fixture must share keys but not cores");
    let w = Wide::new(&[9, 7, 3]);
    let wide = model_of(&w.spec(&[('X', w.blocks[2].q(4))], &[('Z', w.blocks[0].q(10))]));
    assert!(wide.d > 128 && wide.n_s > 128 && wide.num_axes() == 0);

    let models = [&a, &wide, &flipped];
    let gads: Vec<OpenPortGadget> = models.iter().map(|m| OpenPortGadget::new(m.file.clone(), 1).unwrap()).collect();
    let shots: Vec<Vec<Vec<usize>>> = models
        .iter()
        .map(|m| {
            let nl = m.file.core.num_lines();
            let mut v: Vec<Vec<usize>> = (0..nl).map(|i| vec![i]).collect();
            v.extend((0..nl).map(|i| vec![i, (i * 7 + 3) % nl, (i * 5 + 1) % nl]));
            // Unsorted ids with pairs (cancel) and triples (one survives).
            v.extend((0..nl).map(|i| vec![(i + 1) % nl, i, i, (i + 1) % nl, i, (i + 2) % nl]));
            v.push((0..nl).rev().collect());
            v
        })
        .collect();
    let mut shared = ShotScratch::for_model(&a);
    let mut n_rot = 0usize;
    for round in 0..2 {
        for (mi, m) in models.iter().enumerate() {
            let lq: Vec<usize> = (0..m.k).rev().collect();
            for (si, ids) in shots[mi].iter().enumerate() {
                let ps = psi(m.k);
                let seed = (round * 100_000 + mi * 10_000 + si) as u64;
                let (mut sa, mut sb) = (ps.clone(), ps.clone());
                let (mut ra, mut rb) = (ShotRng::new(seed), ShotRng::new(seed));
                let ka = gads[mi].apply_lines_with_scratch(&mut sa, &lq, ids, &mut ra, &mut shared);
                let kb = gads[mi].apply_lines_with_scratch(&mut sb, &lq, ids, &mut rb, &mut ShotScratch::for_model(m));
                match (ka, kb) {
                    (Ok(ka), Ok(kb)) => {
                        assert_eq!(ka, kb, "model {mi} ids {ids:?}");
                        n_rot += usize::from(ka.1 > 0);
                        // Pauli shots: the sparse / inline scratch composition equals `compose`.
                        let inst = m.instrument(&m.compose(ids)).unwrap();
                        if inst.m() == 0 {
                            assert_eq!((&ka.0.detectors, &ka.0.syndrome), (&inst.base_d, &inst.base_s), "model {mi} ids {ids:?}");
                        }
                    }
                    (Err(_), Err(_)) => {}
                    (ka, kb) => panic!("model {mi} ids {ids:?}: shared {ka:?} vs fresh {kb:?}"),
                }
                assert!(sa.amps == sb.amps, "model {mi} ids {ids:?}: shared scratch changed the state");
                assert_eq!(ra.next_u64(), rb.next_u64(), "model {mi} ids {ids:?}: RNG consumption differs");
            }
        }
    }
    assert!(n_rot > 0);
}

/// The in-place diagonalized hot path (`apply_lines_with_scratch`) against the explicit
/// `project_all` + `sample_nu` + `apply_branch` reference on scrambled ports `[3, 0, 4]` of a 5-qubit
/// register: bit-identical state, key and RNG consumption for pure-Z generators (`[[8,3,2]]` CCZ), and
/// the same key / RNG with states within `1e-12` for X / Y-type generators (T followed by H, S, CX).
#[test]
fn diagonalized_apply_matches_projector_reference() {
    let nonz = model_of(
        &OpenPortSpec::bare(
            "X_ERROR(0.1) 0 1 2\nT 0\nT_DAG 1\nT 2\nZ_ERROR(0.05) 1\nH 0\nCX 0 1\nS 2\nH 2\nX_ERROR(0.02) 2\n",
            "T 0 T_DAG 1 T 2 H 0 CX 0 1 S 2 H 2",
            &[0, 1, 2],
        )
        .unwrap(),
    );
    let ccz = c832_ccz_model();
    let lq = [3usize, 0, 4];
    let (mut n_xy, mut n_dep) = (0usize, 0usize);
    for (name, m, exact) in [("X/Y gens", &nonz, false), ("CCZ", &ccz, true)] {
        let gad = OpenPortGadget::new(m.file.clone(), 1).unwrap();
        let mut scratch = ShotScratch::for_model(m);
        let nl = m.file.core.num_lines();
        let mut n_rot = 0usize;
        for i in 0..nl {
            for j in (i + 1)..nl {
                let ids = [i, j];
                let Ok(inst) = m.instrument(&m.compose(&ids)) else { continue };
                if inst.m() == 0 {
                    continue;
                }
                n_rot += 1;
                n_xy += inst.core.gens.iter().filter(|g| g.x != 0).count();
                n_dep += usize::from(!inst.core.state_independent);
                for seed in 0..3u64 {
                    let ps = psi(5);
                    let (mut a, mut b) = (ps.clone(), ps.clone());
                    let (mut ra, mut rb) = (ShotRng::new(seed), ShotRng::new(seed));
                    let ka = gad.apply_lines_with_scratch(&mut a, &lq, &ids, &mut ra, &mut scratch).unwrap();
                    m.file.port.ideal.apply(&mut b.amps, &lq);
                    let proj = inst.project_all(&b.amps, &lq);
                    let nu = inst.sample_nu(&proj, &mut rb);
                    let kb = inst.apply_branch(&nu, &proj, &mut b.amps, &lq).unwrap();
                    assert_eq!(ka, (kb, inst.m()), "{name} {ids:?} seed {seed}");
                    assert_eq!(ra.next_u64(), rb.next_u64(), "{name} {ids:?}: RNG consumption");
                    if exact {
                        assert!(a.amps == b.amps, "{name} {ids:?}: not bit-identical");
                    } else {
                        let err = a.amps.iter().zip(&b.amps).map(|(x, y)| (*x - *y).abs()).fold(0.0, f64::max);
                        assert!(err < 1e-12, "{name} {ids:?}: max err {err:e}");
                    }
                }
            }
        }
        assert!(n_rot > 0, "{name}");
    }
    assert!(n_xy > 0 && n_dep > 0, "fixtures must exercise X/Y-type and state-dependent generators");
}

/// A 7-step `144`-detector window (`> 128`: wide `det_seam_xor` / `tmp_det` stitching) with a zero-detector
/// pass-through step equals the monolithic Stim compile; its `> 128` `transform_detectors` agrees with the
/// `<= 128` path of its 96-detector prefix window, and raw bits beyond a step's detector count are placed
/// verbatim (no seam XOR) in both paths, including past `total_detectors`.
#[test]
fn wide_window_seams_and_out_of_range_raw_bits() {
    let p = 2e-3;
    let (q0, h0, q1) = (wmodel(WG::Qec(false, 3), p), wmodel(WG::H(0), p), wmodel(WG::Qec(true, 3), p));
    let uni = || Some(SeamSpec::uniform_rounds(8, 3));
    let chain: Vec<(&OpenPortModel, WG, Option<SeamSpec>)> = vec![
        (&q0, WG::Qec(false, 3), uni()),
        (&q0, WG::Qec(false, 3), uni()),
        (&q0, WG::Qec(false, 3), uni()),
        (&q0, WG::Qec(false, 3), uni()),
        (&h0, WG::H(0), Some(SeamSpec::passthrough(8))),
        (&q1, WG::Qec(true, 3), uni()),
        (&q1, WG::Qec(true, 3), None),
    ];
    let window = |n: usize| {
        let steps: Vec<WindowStep> = chain[..n]
            .iter()
            .enumerate()
            .map(|(s, c)| WindowStep { model: c.0, qubits: vec![0], seam: if s + 1 < n { c.2.clone() } else { None } })
            .collect();
        WindowDem::build(&steps).unwrap()
    };
    let (w, pre) = (window(7), window(5));
    assert_eq!((w.total_detectors, pre.total_detectors), (144, 96));
    let (mono, mono_d) = monolithic(&chain.iter().map(|c| c.1).collect::<Vec<_>>(), p, 1, "H 26\n");
    assert_eq!(mono_d, w.total_detectors);
    assert_same_edges("7-step wide window", &window_edges(&w, 1), &mono);

    let counts: Vec<usize> = chain.iter().map(|c| c.0.d).collect();
    let mut st = 0x51de_u64;
    for trial in 0..200u64 {
        let raw: Vec<BitMask> = counts
            .iter()
            .enumerate()
            .map(|(s, &d)| bm((0..d).filter(|&b| hash2(trial, s * 1000 + b) & 3 == 0)))
            .collect();
        let r: Vec<&BitMask> = raw.iter().collect();
        let full = w.transform_detectors(&r).unwrap();
        assert_eq!(pre.transform_detectors(&r[..5]).unwrap(), bits_below(&full, w.det_offsets[5]), "trial {trial}");
        // Out-of-range raw bits: step s (incl. the last step and the zero-detector step) gets bit d_s + e.
        st = hash2(st, trial as usize);
        let s = (st % 7) as usize;
        let e = (st >> 8) as usize % 40;
        let mut oob = raw.clone();
        oob[s].flip(counts[s] + e);
        let ro: Vec<&BitMask> = oob.iter().collect();
        let mut want = full.clone();
        want.flip(w.det_offsets[s] + counts[s] + e);
        assert_eq!(w.transform_detectors(&ro).unwrap(), want, "trial {trial}: step {s} raw bit {}", counts[s] + e);
        if s < 5 {
            let mut want_pre = pre.transform_detectors(&r[..5]).unwrap();
            want_pre.flip(pre.det_offsets[s] + counts[s] + e);
            assert_eq!(pre.transform_detectors(&ro[..5]).unwrap(), want_pre, "trial {trial}: prefix step {s}");
        }
    }
}

/// `merged_edges` / `to_dem_text` on crafted edges (duplicates, same `(d, L)` with different `syn_out`,
/// `p = 0` and `p > 0` unpushable edges, trivial / syndrome-only / pure-logical edges, `p = 1` pairs that
/// XOR-cancel to `0`, inline and heap detector masks) equal the original two-level `BTreeMap` merge, and
/// both outputs are sorted by the numeric detector order.
#[test]
fn merged_edges_and_dem_text_match_two_level_reference() {
    let m = wmodel(WG::Qec(false, 3), 2e-3);
    let mut w = WindowDem::build(&[WindowStep { model: &m, qubits: vec![0], seam: None }]).unwrap();
    let lp = |x: u64, z: u64| Some(LPauli::hermitian(x, z));
    let e = |prob: f64, d: BitMask, s: BitMask, l: Option<LPauli>| xtim_rs::open_port::WindowEdge {
        prob,
        detectors: d,
        syn_out: s,
        logical_out: l,
        source_step: 0,
        source_line: 0,
    };
    let z = BitMask::ZERO;
    let edges = vec![
        e(0.1, bm([5]), z.clone(), lp(1, 0)),
        e(0.2, bm([5]), z.clone(), lp(1, 0)),
        e(0.3, bm([5]), bm([2]), lp(1, 0)),
        e(0.05, bm([3, 130]), z.clone(), None),
        e(0.07, bm([3, 130]), z.clone(), lp(0, 0)),
        e(0.0, bm([200]), z.clone(), None),
        e(0.4, z.clone(), z.clone(), lp(0, 0)),
        e(0.15, z.clone(), bm([1]), lp(0, 0)),
        e(0.25, z.clone(), z.clone(), lp(0, 1)),
        e(0.5, bm([64]), z.clone(), lp(1, 1)),
        e(0.5, bm([64]), z.clone(), lp(1, 1)),
        e(1.0, bm([0, 63]), z.clone(), lp(0, 1)),
        e(1.0, bm([0, 63]), z.clone(), lp(0, 1)),
        e(0.3, bm([200]), bm([140]), lp(1, 0)),
        e(0.01, bm([127]), z.clone(), lp(0, 0)),
    ];
    type K3 = (BitMask, BitMask, Option<(u64, u64)>);
    let reference = |edges: &[xtim_rs::open_port::WindowEdge], ignore: bool| {
        let mut m1: BTreeMap<K3, f64> = BTreeMap::new();
        for e in edges {
            let lk = e.logical_out.map(|l| l.bell_flips());
            if !(e.detectors.is_zero() && e.syn_out.is_zero() && lk == Some((0, 0))) {
                merge_into(&mut m1, (e.detectors.clone(), e.syn_out.clone(), lk), e.prob);
            }
        }
        m1.retain(|_, p| *p > 0.0);
        let mut m2: BTreeMap<(BitMask, BitMask), f64> = BTreeMap::new();
        for ((d, _, lk), p) in &m1 {
            let (lx, lz) = match lk {
                Some(b) => *b,
                None if ignore => (0, 0),
                None => return Err(()),
            };
            let o = bm((0..64).flat_map(|j| [(lx >> j & 1 == 1).then_some(2 * j), (lz >> j & 1 == 1).then_some(2 * j + 1)]).flatten());
            if !(d.is_zero() && o.is_zero()) {
                merge_into(&mut m2, (d.clone(), o), *p);
            }
        }
        m2.retain(|_, p| *p > 0.0);
        Ok((m1, m2))
    };
    let close = |label: &str, a: &BTreeMap<(BitMask, BitMask), f64>, b: &BTreeMap<(BitMask, BitMask), f64>| {
        assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>(), "{label}");
        for (k, x) in a {
            assert!((x - b[k]).abs() < 1e-15, "{label} {k:?}: {x} vs {}", b[k]);
        }
    };
    let sorted_dets = |text: &str| -> Vec<BitMask> {
        text.lines()
            .map(|l| bm(l.split_whitespace().filter_map(|t| t.strip_prefix('D')).map(|i| i.parse::<usize>().unwrap())))
            .collect()
    };
    for (label, edges, ignore) in [
        ("all, ignore", edges.clone(), true),
        ("no p > 0 unpushable", edges.iter().filter(|e| !(e.logical_out.is_none() && e.prob > 0.0)).cloned().collect(), false),
    ] {
        w.edges = edges;
        let (m1, m2) = reference(&w.edges, ignore).unwrap();
        let merged = w.merged_edges();
        assert!(merged.windows(2).all(|p| (&p[0].1, &p[0].2, p[0].3) < (&p[1].1, &p[1].2, p[1].3)), "{label}: merged order");
        assert_eq!(merged.len(), m1.len(), "{label}");
        for (p, d, s, lk) in &merged {
            assert!((p - m1[&(d.clone(), s.clone(), *lk)]).abs() < 1e-15, "{label}: merged {d:?}");
        }
        let text = w.to_dem_text(ignore).unwrap();
        close(label, &dem_edges(&text), &m2);
        let dets = sorted_dets(&text);
        assert!(dets.windows(2).all(|p| p[0] <= p[1]), "{label}: DEM lines not in numeric detector order");
        assert!(!text.contains("D0 D63"), "{label}: p = 1 pair must XOR-cancel");
    }
    w.edges = edges;
    assert!(reference(&w.edges, false).is_err());
    assert!(w.to_dem_text(false).is_err(), "a p > 0 unpushable edge must be rejected");
}

#[test]
fn transform_detectors_into_matches_with_prior_on_dirty_scratch() {
    // Exercise both inline (`total_detectors <= 128`) and wide (`> 128`) windows, nonzero prior
    // frames, out-of-range raw detector bits (including past the 128-bit inline boundary), GF(2)
    // linearity in the prior frame, and arbitrary (dirty, oversized) caller scratch.
    let q0 = wmodel(WG::Qec(false, 3), 2e-3); // 24 detectors per step, 8 stabilizers
    let uni = || Some(SeamSpec::uniform_rounds(8, 3));
    let w_wide = WindowDem::build(&[
        WindowStep { model: &q0, qubits: vec![0], seam: uni() },
        WindowStep { model: &q0, qubits: vec![0], seam: uni() },
        WindowStep { model: &q0, qubits: vec![0], seam: uni() },
        WindowStep { model: &q0, qubits: vec![0], seam: uni() },
        WindowStep { model: &q0, qubits: vec![0], seam: uni() },
        WindowStep { model: &q0, qubits: vec![0], seam: None },
    ])
    .unwrap();
    let w_narrow = WindowDem::build(&[
        WindowStep { model: &q0, qubits: vec![0], seam: uni() },
        WindowStep { model: &q0, qubits: vec![0], seam: None },
    ])
    .unwrap();
    assert!(w_narrow.total_detectors <= 128 && w_wide.total_detectors > 128);

    let mut acc = Vec::new();
    let mut out = Vec::new();
    let mut rng = ShotRng::new(0x7007_1234);
    // Scratch contents left by a previous (or foreign) use must never leak into the result.
    let poison = |acc: &mut Vec<u64>, out: &mut Vec<usize>, rng: &mut ShotRng| {
        let len = (rng.next_u64() % 9) as usize;
        acc.clear();
        acc.extend((0..len).map(|_| rng.next_u64() | 1));
        out.clear();
        out.extend([7, 3, 999]);
    };

    // Wide 6-step parity across 40 random patterns including out-of-range raw bits.
    for case in 0..40usize {
        let mut raws = vec![BitMask::ZERO; 6];
        let mut prior = BitMask::ZERO;
        for r in &mut raws {
            for _ in 0..4 {
                r.flip((rng.next_u64() as usize) % 24);
            }
        }
        if case % 5 == 0 {
            raws[5].flip(150); // out-of-range raw bit beyond step_det_counts
        }
        for _ in 0..(case % 5) {
            prior.flip((rng.next_u64() as usize) % 8);
        }
        let refs: Vec<&BitMask> = raws.iter().collect();
        let want = w_wide.transform_detectors_with_prior(&refs, &prior).unwrap();
        poison(&mut acc, &mut out, &mut rng);
        w_wide
            .transform_detectors_into(&refs, &prior, &mut acc, &mut out)
            .unwrap();
        assert_eq!(out, want.iter_ones().collect::<Vec<_>>(), "wide case {case}");
        let zeros = vec![BitMask::ZERO; 6];
        let zrefs: Vec<&BitMask> = zeros.iter().collect();
        let lin = w_wide.transform_detectors(&refs).unwrap() ^ w_wide.transform_detectors_with_prior(&zrefs, &prior).unwrap();
        assert_eq!(want, lin, "wide case {case}: prior frame must act linearly");
    }

    // Narrow 2-step parity with zero and nonzero prior frames: the zero-prior result comes from the
    // independent inline `BitMask` path of `transform_detectors`, including raw bits >= 128.
    for case in 0..40usize {
        let mut r0 = BitMask::ZERO;
        let mut r1 = BitMask::ZERO;
        let mut prior = BitMask::ZERO;
        for _ in 0..4 {
            r0.flip((rng.next_u64() as usize) % 24);
            r1.flip((rng.next_u64() as usize) % 24);
        }
        if case % 3 == 1 {
            r1.flip(200); // global bit 224: heap-backed, past the 128-bit inline window
        }
        if case % 3 == 2 {
            r0.flip(30); // in-range global bit of step 1, but no seam rule (beyond step 0's 24)
        }
        if case % 2 == 1 {
            prior.flip(case % 8);
        }
        let inline = w_narrow.transform_detectors(&[&r0, &r1]).unwrap();
        let want = w_narrow.transform_detectors_with_prior(&[&r0, &r1], &prior).unwrap();
        let prior_only = w_narrow.transform_detectors_with_prior(&[&BitMask::ZERO, &BitMask::ZERO], &prior).unwrap();
        assert_eq!(want, inline.clone() ^ prior_only, "narrow case {case}: prior frame must act linearly");
        poison(&mut acc, &mut out, &mut rng);
        w_narrow
            .transform_detectors_into(&[&r0, &r1], &BitMask::ZERO, &mut acc, &mut out)
            .unwrap();
        assert_eq!(out, inline.iter_ones().collect::<Vec<_>>(), "narrow inline case {case}");
        poison(&mut acc, &mut out, &mut rng);
        w_narrow
            .transform_detectors_into(&[&r0, &r1], &prior, &mut acc, &mut out)
            .unwrap();
        assert_eq!(out, want.iter_ones().collect::<Vec<_>>(), "narrow case {case}");
    }

    // Errors leave `out_dets` empty, and the scratch stays reusable afterwards.
    let mut bad_prior = BitMask::ZERO;
    bad_prior.set(8);
    let mut r0 = BitMask::ZERO;
    r0.set(3);
    let z = BitMask::ZERO;
    for (raws, prior) in [(vec![&r0, &z, &z, &z, &z, &z], &bad_prior), (vec![&r0, &z], &z)] {
        poison(&mut acc, &mut out, &mut rng);
        assert!(w_wide.transform_detectors_into(&raws, prior, &mut acc, &mut out).is_err());
        assert!(out.is_empty(), "stale out_dets after error");
    }
    let want = w_wide.transform_detectors(&[&r0, &z, &z, &z, &z, &z]).unwrap();
    w_wide
        .transform_detectors_into(&[&r0, &z, &z, &z, &z, &z], &z, &mut acc, &mut out)
        .unwrap();
    assert_eq!(out, want.iter_ones().collect::<Vec<_>>());
}

#[test]
fn build_with_edges_and_build_dem_text_match_build() {
    // 1) Multi-step 3-step window `[QEC(L0), H, QEC(L1)]` (exercises passthrough seam + multi-step T).
    let q0 = wmodel(WG::Qec(false, 3), 2e-3);
    let h01 = wmodel(WG::H(0), 2e-3);
    let q1 = wmodel(WG::Qec(true, 3), 2e-3);
    let steps_3 = [
        WindowStep { model: &q0, qubits: vec![0], seam: Some(SeamSpec::uniform_rounds(8, 3)) },
        WindowStep { model: &h01, qubits: vec![0], seam: Some(SeamSpec::passthrough(8)) },
        WindowStep { model: &q1, qubits: vec![0], seam: None },
    ];
    let w_full = WindowDem::build(&steps_3).unwrap();
    let mut streamed = Vec::new();
    let w_stream = WindowDem::build_with_edges(&steps_3, |e| {
        assert!(e.detectors.windows(2).all(|w| w[0] < w[1]));
        assert!(e.syn_out.windows(2).all(|w| w[0] < w[1]));
        streamed.push((
            e.prob,
            e.detectors.to_vec(),
            e.syn_out.to_vec(),
            e.logical_out,
            e.source_step,
            e.source_line,
        ));
        Ok(())
    })
    .unwrap();
    assert_eq!(w_stream.total_detectors, w_full.total_detectors);
    assert_eq!(streamed.len(), w_full.edges.len());
    for (got, want) in streamed.iter().zip(&w_full.edges) {
        assert_eq!(got.0, want.prob);
        assert_eq!(got.1, want.detectors.iter_ones().map(|b| b as u32).collect::<Vec<_>>());
        assert_eq!(got.2, want.syn_out.iter_ones().map(|b| b as u32).collect::<Vec<_>>());
        assert_eq!(got.3, want.logical_out);
        assert_eq!(got.4, want.source_step);
        assert_eq!(got.5, want.source_line);
    }
    assert_eq!(
        WindowDem::build_dem_text(&steps_3, false).unwrap(),
        w_full.to_dem_text(false).unwrap()
    );
    // Transform tables on `w_stream` match `w_full` with nonzero prior frame.
    let mut r0 = BitMask::ZERO;
    r0.set(1);
    r0.set(17);
    let mut r2 = BitMask::ZERO;
    r2.set(5);
    let mut prior = BitMask::ZERO;
    prior.set(0);
    prior.set(6);
    assert_eq!(
        w_stream.transform_detectors_with_prior(&[&r0, &BitMask::ZERO, &r2], &prior).unwrap(),
        w_full.transform_detectors_with_prior(&[&r0, &BitMask::ZERO, &r2], &prior).unwrap(),
    );

    // 2) Rotating non-Clifford RM15 step as BOTH last step and non-last step (with seam!).
    let rm_qec = rm_model(&rm_qec_body(1e-3), "I");
    let rm_t = rm_model(&rm_t_body(1e-3, true), "T_DAG 0");
    assert!(rm_t.num_axes() > 0);
    let last_rm: Vec<BitMask> = (0..14).map(|i| bm([2 * i])).collect();
    let steps_rm_last = [
        WindowStep {
            model: &rm_qec,
            qubits: vec![0],
            seam: Some(SeamSpec::custom((0..14).map(|i| (i < 4).then_some(i)).collect(), last_rm.clone())),
        },
        WindowStep { model: &rm_t, qubits: vec![0], seam: None },
    ];
    let w_rm_last = WindowDem::build(&steps_rm_last).unwrap();
    assert!(WindowDem::build_dem_text(&steps_rm_last, false).is_err());
    assert_eq!(
        WindowDem::build_dem_text(&steps_rm_last, true).unwrap(),
        w_rm_last.to_dem_text(true).unwrap()
    );

    // Non-last rotating step: `[RM15 T_DAG, RM15 QEC]` with full 14-bit seam into Clifford QEC.
    // Independently verify every rotating-line branch against `rm_t.single_fault_table(true)` +
    // manual seam propagation through `rm_qec`'s input lines!
    let seam_t_to_qec = SeamSpec::custom((0..14).map(Some).collect(), last_rm);
    let steps_rm_first = [
        WindowStep { model: &rm_t, qubits: vec![0], seam: Some(seam_t_to_qec.clone()) },
        WindowStep { model: &rm_qec, qubits: vec![0], seam: None },
    ];
    let w_rm_first = WindowDem::build(&steps_rm_first).unwrap();
    assert_eq!(
        WindowDem::build_dem_text(&steps_rm_first, false).unwrap(),
        w_rm_first.to_dem_text(false).unwrap()
    );
    let qec_in: Vec<(BitMask, BitMask, LPauli)> = (0..14)
        .map(|j| {
            let c = rm_qec.compose(&[j]);
            let mut d_shift = BitMask::ZERO;
            d_shift.xor_shifted(&c.d, rm_t.d);
            (d_shift, c.s, LPauli::from_bell_flips(c.lx, c.lz))
        })
        .collect();
    let t_table = rm_t.single_fault_table(true).unwrap();
    assert!(t_table.iter().any(|b| b.is_rotating), "RM15 T step must have odd-rotating branches");
    let step0_edges: Vec<_> = w_rm_first.edges.iter().filter(|e| e.source_step == 0).collect();
    assert_eq!(step0_edges.len(), t_table.len());
    for (got, br) in step0_edges.iter().zip(&t_table) {
        let mut raw_d = br.detectors.clone();
        let mut syn = BitMask::ZERO;
        let mut lp = br.logical.unwrap();
        for sb in br.syndrome.iter_ones() {
            raw_d ^= &qec_in[sb].0;
            syn ^= &qec_in[sb].1;
            lp = lp.mul(&qec_in[sb].2);
        }
        // Apply seam basis change: for each stabilizer i, XOR qec_in[i].0 iff raw_d & last_rm[i] has odd parity.
        let mut stitched_d = raw_d.clone();
        for (i, mask) in seam_t_to_qec.last_round_detectors.iter().enumerate() {
            if raw_d.parity_and(mask) {
                stitched_d ^= &qec_in[i].0;
            }
        }
        assert_eq!(got.prob, br.prob);
        assert_eq!(got.detectors, stitched_d, "rotating line {} seam-stitched dets", br.line);
        assert_eq!(got.syn_out, syn, "rotating line {} syn_out", br.line);
        assert_eq!(got.logical_out, Some(lp), "rotating line {} logical_out", br.line);
        assert_eq!(got.source_line, br.line);
    }

    // 3) Closure error in `build_with_edges` short-circuits immediately.
    let mut seen = 0usize;
    let err = WindowDem::build_with_edges(&steps_3, |_| {
        seen += 1;
        if seen == 3 {
            Err(xtim_rs::XtimError::InvalidArg("stop early".into()))
        } else {
            Ok(())
        }
    });
    assert!(err.is_err());
    assert_eq!(seen, 3);
}
