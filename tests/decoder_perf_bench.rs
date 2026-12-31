//! Comprehensive GoSC-scale decoder performance benchmark (`#[ignore]`, release mode).
//!
//! Measures setup and per-shot hot-path latency across all three GoSC + cultivation regimes:
//! 1. **Regime 1 — Real `OpenPort` + `WindowMwpmSet` sliding windows** (`d = 7, 11, 15, 19`,
//!    `p = 1e-3` & `3e-3`): `compile_ms`, `win_build_ms`, `sample_us`, `extract_us`,
//!    `decode_pairs_us`, `decode_edges_us`, and reconstruction share `(edges - pairs) / edges`.
//! 2. **Regime 1B & 2 — Large 3D CSS corridors & coupled non-CSS twist graphs** (`d = 7, 11, 15, 19, 25`,
//!    corridor `L = 1, 6`, coupled `X+Z` twist): `V` up to `~25,000`, `decode_pairs_us` vs `decode_edges_us`.
//! 3. **Regime 3 — Complementary-gap decoding (`v_obs` flood)** at `d = 7, 9, 11, 15` (`p = 5e-4, 1e-3, 2e-3`),
//!    breaking down defect-count distribution (`0, 1, 2, 3+`) and `w0` vs `w1` (`v_obs`) cost.
//!
//! Run with:
//! `cargo test --release --test decoder_perf_bench -- --ignored --nocapture`

use std::fs::{self, File};
use std::io::Write;
use std::time::Instant;

use xtim_rs::mwpm::{BoundedMatch, SparseMwpmGraph, SparseMwpmScratch, BOUNDARY};
use xtim_rs::open_port::{
    compile_open_port, BitMask, CodeBlock, Contract, LogicalCircuit, LogicalState, OpenPortGadget,
    OpenPortSpec, SeamSpec, ShotRng, SubgraphSpec, WindowMwpmScratch, WindowMwpmSet, WindowStep,
};

fn fmt_qs(qs: &[usize]) -> String {
    qs.iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" ")
}

fn fmt_pairs(ps: &[(usize, usize)]) -> String {
    ps.iter().map(|(a, b)| format!("{a} {b}")).collect::<Vec<_>>().join(" ")
}

fn first_one(w: &[u64]) -> Option<usize> {
    for (wi, &word) in w.iter().enumerate() {
        if word != 0 {
            return Some(wi * 64 + word.trailing_zeros() as usize);
        }
    }
    None
}

/// Minimal arbitrary-distance rotated surface-code QEC gadget builder (no `u128` cap!).
fn build_rotated_qec_gadget(d: usize, p: f64, seed: u64) -> (OpenPortGadget, usize, usize) {
    let n = d * d;
    let ns = n - 1;
    let nx = ns / 2;
    let q = |r: isize, c: isize| -> Option<usize> {
        (r >= 0 && r < d as isize && c >= 0 && c < d as isize)
            .then_some((r as usize) * d + (c as usize))
    };
    let (mut x_p, mut z_p) = (Vec::new(), Vec::new());
    for pr in 0..(d as isize - 1) {
        for pc in 0..(d as isize - 1) {
            let (nw, ne, sw, se) = (q(pr, pc), q(pr, pc + 1), q(pr + 1, pc), q(pr + 1, pc + 1));
            if (pr + pc) & 1 == 0 {
                x_p.push([nw, ne, sw, se]);
            } else {
                z_p.push([nw, sw, ne, se]);
            }
        }
    }
    for pc in 0..(d as isize - 1) {
        if pc & 1 == 1 {
            x_p.push([None, None, q(0, pc), q(0, pc + 1)]);
        } else {
            x_p.push([q(d as isize - 1, pc), q(d as isize - 1, pc + 1), None, None]);
        }
    }
    for pr in 0..(d as isize - 1) {
        if pr & 1 == 0 {
            z_p.push([None, None, q(pr, 0), q(pr + 1, 0)]);
        } else {
            z_p.push([q(pr, d as isize - 1), q(pr + 1, d as isize - 1), None, None]);
        }
    }
    let to_v = |ord: &[Option<usize>; 4]| -> Vec<usize> { ord.iter().flatten().copied().collect() };
    let xs: Vec<Vec<usize>> = x_p.iter().map(to_v).collect();
    let zs: Vec<Vec<usize>> = z_p.iter().map(to_v).collect();
    let lx: Vec<usize> = (0..d).map(|r| r * d).collect();
    let lz: Vec<usize> = (0..d).collect();

    let mk_mask = |v: &[usize]| -> Vec<u64> {
        let mut w = vec![0u64; n.div_ceil(64)];
        for &i in v {
            w[i >> 6] |= 1u64 << (i & 63);
        }
        w
    };
    let mask_to_vec = |w: &[u64]| -> Vec<usize> {
        let mut out = Vec::new();
        for (wi, &word) in w.iter().enumerate() {
            let mut x = word;
            while x != 0 {
                out.push(wi * 64 + x.trailing_zeros() as usize);
                x &= x - 1;
            }
        }
        out
    };
    let rref = |rows: &[Vec<u64>]| -> (Vec<usize>, Vec<Vec<u64>>, Vec<Vec<u64>>) {
        let nw = n.div_ceil(64);
        let mw = rows.len().div_ceil(64);
        let (mut pivs, mut rr, mut tr): (Vec<usize>, Vec<Vec<u64>>, Vec<Vec<u64>>) =
            (Vec::new(), Vec::new(), Vec::new());
        for (idx, row) in rows.iter().enumerate() {
            let mut v = row.clone();
            let mut u = vec![0u64; mw];
            u[idx >> 6] |= 1u64 << (idx & 63);
            for ((&p, pr), pu) in pivs.iter().zip(&rr).zip(&tr) {
                if (v[p >> 6] >> (p & 63)) & 1 != 0 {
                    for i in 0..nw { v[i] ^= pr[i]; }
                    for i in 0..mw { u[i] ^= pu[i]; }
                }
            }
            if let Some(p) = first_one(&v) {
                for (pr, pu) in rr.iter_mut().zip(&mut tr) {
                    if (pr[p >> 6] >> (p & 63)) & 1 != 0 {
                        for i in 0..nw { pr[i] ^= v[i]; }
                        for i in 0..mw { pu[i] ^= u[i]; }
                    }
                }
                pivs.push(p);
                rr.push(v);
                tr.push(u);
            }
        }
        (pivs, rr, tr)
    };
    let pstr = |ty: char, v: &[usize]| -> String {
        v.iter().map(|&i| format!("{ty}{i}")).collect::<Vec<_>>().join("*")
    };
    let x_masks: Vec<Vec<u64>> = xs.iter().map(|v| mk_mask(v)).collect();
    let z_masks: Vec<Vec<u64>> = zs.iter().map(|v| mk_mask(v)).collect();
    let lx_m = mk_mask(&lx);
    let lz_m = mk_mask(&lz);
    let (xp, xr, _) = rref(&x_masks);
    let mut lred = lx_m.clone();
    for (&p, r) in xp.iter().zip(&xr) {
        if (lred[p >> 6] >> (p & 63)) & 1 != 0 {
            for i in 0..lred.len() { lred[i] ^= r[i]; }
        }
    }
    let inp = first_one(&lred).unwrap();
    let mut enc = String::new();
    for q in mask_to_vec(&lred) {
        if q != inp {
            enc.push_str(&format!("CX {inp} {q}\n"));
        }
    }
    enc.push('H');
    for &p in &xp { enc.push_str(&format!(" {p}")); }
    enc.push('\n');
    for (&p, r) in xp.iter().zip(&xr) {
        for q in mask_to_vec(r) {
            if q != p { enc.push_str(&format!("CX {p} {q}\n")); }
        }
    }
    let mut stabs: Vec<String> = xs.iter().map(|v| pstr('X', v)).collect();
    stabs.extend(zs.iter().map(|v| pstr('Z', v)));
    let solve_d = |st: &[Vec<u64>], lg: &Vec<u64>, ty: char| -> Vec<String> {
        let mut mat = st.to_vec();
        mat.push(lg.clone());
        let (pivs, _, tr) = rref(&mat);
        (0..st.len())
            .map(|i| {
                let qs: Vec<usize> = pivs
                    .iter()
                    .enumerate()
                    .filter(|&(r, _)| (tr[r][i >> 6] >> (i & 63)) & 1 != 0)
                    .map(|(_, &p)| p)
                    .collect();
                pstr(ty, &qs)
            })
            .collect()
    };
    let mut destabs = solve_d(&x_masks, &lx_m, 'Z');
    destabs.extend(solve_d(&z_masks, &lz_m, 'X'));

    let mut plaquettes = Vec::with_capacity(ns);
    for ord in x_p { plaquettes.push((true, ord)); }
    for ord in z_p { plaquettes.push((false, ord)); }
    let data: Vec<usize> = (0..n).collect();
    let anc: Vec<usize> = (n..n + ns).collect();
    let anc_all = fmt_qs(&anc);
    let anc_x = fmt_qs(&anc[..nx]);
    let data_all = fmt_qs(&data);
    let mut body = String::new();
    for r in 0..d {
        body.push_str(&format!("DEPOLARIZE1({p}) {data_all}\n"));
        body.push_str(&format!("R {anc_all}\nX_ERROR({p}) {anc_all}\n"));
        body.push_str(&format!("H {anc_x}\nDEPOLARIZE1({p}) {anc_x}\n"));
        for step in 0..4 {
            let mut pairs = Vec::new();
            for (i, &(is_x, ord)) in plaquettes.iter().enumerate() {
                if let Some(lq) = ord[step] {
                    pairs.push(if is_x { (anc[i], data[lq]) } else { (data[lq], anc[i]) });
                }
            }
            if !pairs.is_empty() {
                let j = fmt_pairs(&pairs);
                body.push_str(&format!("CX {j}\nDEPOLARIZE2({p}) {j}\n"));
            }
        }
        body.push_str(&format!("H {anc_x}\nDEPOLARIZE1({p}) {anc_x}\nM({p}) {anc_all}\n"));
        for i in 0..ns {
            let cur = ns - i;
            if r == 0 {
                body.push_str(&format!("DETECTOR rec[-{cur}]\n"));
            } else {
                body.push_str(&format!("DETECTOR rec[-{cur}] rec[-{}]\n", cur + ns));
            }
        }
    }
    let cb_in = CodeBlock {
        logical_x: vec![pstr('X', &lx)],
        logical_z: vec![pstr('Z', &lz)],
        stabilizers: stabs.clone(),
        destabilizers: destabs,
    };
    let cb_out = CodeBlock {
        logical_x: vec![pstr('X', &lx)],
        logical_z: vec![pstr('Z', &lz)],
        stabilizers: stabs,
        destabilizers: Vec::new(),
    };
    let f = compile_open_port(&OpenPortSpec {
        k: 1,
        body,
        ideal: LogicalCircuit::parse("I", 1).unwrap(),
        input_qubits: vec![inp],
        input_encoder: enc,
        input_code: Some(cb_in),
        input_frame: true,
        output_code: cb_out,
        contract: Contract::PauliFrame,
    })
    .unwrap();
    (OpenPortGadget::new(f, seed).unwrap(), ns, nx)
}

/// Build a synthetic 3D circuit-level-like surface-code lattice-surgery graph (`w_x × w_y × t_rounds`)
/// with diagonal hook edges, optional `X+Z` coupled twist layer (`coupled_twist = true`), and optional
/// `v_obs` complementary-gap virtual vertex (`with_v_obs = true`).
fn build_3d_grid_graph(
    wx: usize,
    wy: usize,
    t_rounds: usize,
    p: f64,
    coupled_twist: bool,
    with_v_obs: bool,
) -> (SparseMwpmGraph, Vec<(u32, u32, f64)>, Option<u32>) {
    let layers = if coupled_twist { 2 } else { 1 };
    let n_base = layers * t_rounds * wx * wy;
    let v_obs = with_v_obs.then_some(n_base as u32);
    let n_nodes = n_base + usize::from(with_v_obs);
    let vid = |lay: usize, t: usize, x: usize, y: usize| -> u32 {
        (((lay * t_rounds + t) * wx + x) * wy + y) as u32
    };
    let p_space = 2.0 * p;
    let p_time = 2.5 * p;
    let p_diag = 0.8 * p;
    let p_twist = 1.5 * p;
    let to_w = |pr: f64| -> u32 { (((1.0 - pr) / pr).ln() * 1000.0).round().max(1.0) as u32 };

    let mut edges: Vec<(u32, u32, u32)> = Vec::new();
    let mut prob_edges: Vec<(u32, u32, f64)> = Vec::new();
    for lay in 0..layers {
        for t in 0..t_rounds {
            for x in 0..wx {
                for y in 0..wy {
                    let u = vid(lay, t, x, y);
                    // Space X
                    if x + 1 < wx {
                        let v = vid(lay, t, x + 1, y);
                        edges.push((u, v, to_w(p_space)));
                        prob_edges.push((u, v, p_space));
                    } else {
                        // Right boundary -> BOUNDARY
                        edges.push((u, BOUNDARY, to_w(p_space)));
                        prob_edges.push((u, BOUNDARY, p_space));
                    }
                    if x == 0 {
                        // Left boundary -> v_obs (if gap graph) or BOUNDARY
                        let dst = v_obs.unwrap_or(BOUNDARY);
                        edges.push((u, dst, to_w(p_space)));
                        prob_edges.push((u, dst, p_space));
                    }
                    // Space Y
                    if y + 1 < wy {
                        let v = vid(lay, t, x, y + 1);
                        edges.push((u, v, to_w(p_space)));
                        prob_edges.push((u, v, p_space));
                    }
                    // Time + spacetime hooks
                    if t + 1 < t_rounds {
                        let vt = vid(lay, t + 1, x, y);
                        edges.push((u, vt, to_w(p_time)));
                        prob_edges.push((u, vt, p_time));
                        if x + 1 < wx {
                            let vd = vid(lay, t + 1, x + 1, y);
                            edges.push((u, vd, to_w(p_diag)));
                            prob_edges.push((u, vd, p_diag));
                        }
                        if y + 1 < wy {
                            let vd = vid(lay, t + 1, x, y + 1);
                            edges.push((u, vd, to_w(p_diag)));
                            prob_edges.push((u, vd, p_diag));
                        }
                    }
                    // Coupled twist seam connecting X (lay 0) and Z (lay 1) along central line y == wy/2
                    if coupled_twist && lay == 0 && y == wy / 2 {
                        let vz = vid(1, t, x, y);
                        edges.push((u, vz, to_w(p_twist)));
                        prob_edges.push((u, vz, p_twist));
                    }
                }
            }
        }
    }
    let g = SparseMwpmGraph::from_edges(n_nodes, &edges).unwrap();
    (g, prob_edges, v_obs)
}

fn sample_defects(prob_edges: &[(u32, u32, f64)], n_nodes: usize, v_obs: Option<u32>, shots: usize, seed: u64) -> Vec<Vec<u32>> {
    let mut rng = ShotRng::new(seed);
    let mut parity = vec![false; n_nodes];
    let mut out = Vec::with_capacity(shots);
    let mut touched = Vec::new();
    // Geometric skip sampling for speed when generating thousands of shots on large graphs!
    let mut p_inv_ln: Vec<f64> = prob_edges.iter().map(|&(_, _, pr)| 1.0 / (1.0 - pr).ln()).collect();
    let _ = &mut p_inv_ln;
    for _ in 0..shots {
        touched.clear();
        for &(u, v, pr) in prob_edges {
            if rng.next_f64() < pr {
                let ui = u as usize;
                if !parity[ui] { touched.push(u); }
                parity[ui] = !parity[ui];
                if v != BOUNDARY && Some(v) != v_obs {
                    let vi = v as usize;
                    if !parity[vi] { touched.push(v); }
                    parity[vi] = !parity[vi];
                }
            }
        }
        let mut defs = Vec::new();
        for &u in &touched {
            if parity[u as usize] {
                defs.push(u);
                parity[u as usize] = false;
            }
        }
        defs.sort_unstable();
        out.push(defs);
    }
    out
}

#[test]
#[ignore]
fn bench_windowed_and_gap_decoders_gosc_scale() {
    fs::create_dir_all("target").unwrap();
    let mut csv = File::create("target/decoder_bench_results.csv").unwrap();
    writeln!(
        csv,
        "regime,label,d,p,V,E,shots,compile_ms,build_ms,sample_us,extract_us,pairs_us,edges_us,reconstruct_pct,avg_defs,extra"
    )
    .unwrap();

    // ========================================================================
    // 1. Real OpenPort + WindowMwpmSet sliding-window benchmark (d = 7, 11, 15, 19)
    // ========================================================================
    println!("\n=== REGIME 1: Real OpenPort + WindowMwpmSet Sliding Windows (d = 7..19) ===");
    println!(
        "{:>4} | {:>6} | {:>5} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>7} | {:>6}",
        "d", "p", "V_sub", "comp_ms", "build_ms", "samp_us", "extr_us", "pair_us", "edge_us", "rec_%", "defs"
    );
    for &d in &[7usize, 11, 15, 19] {
        for &p in &[1e-3, 3e-3] {
            let shots = if d <= 11 { 2000 } else if d == 15 { 800 } else { 300 };
            let t0 = Instant::now();
            let (mut gad, ns, nx) = build_rotated_qec_gadget(d, p, 0x100 + d as u64);
            let comp_ms = t0.elapsed().as_secs_f64() * 1e3;

            let cur_off = gad.model.d;
            let tot = 2 * cur_off;
            let mut com = vec![false; tot];
            let (mut x_dets, mut z_dets) = (Vec::new(), Vec::new());
            for r in 0..d {
                for i in 0..nx {
                    let gx = r * ns + i;
                    let gz = r * ns + nx + i;
                    com[gx] = true;
                    com[gz] = true;
                    x_dets.push(gx);
                    z_dets.push(gz);
                }
            }
            for r in 0..d {
                for i in 0..nx {
                    x_dets.push(cur_off + r * ns + i);
                    z_dets.push(cur_off + r * ns + nx + i);
                }
            }
            let t_b = Instant::now();
            let win = WindowMwpmSet::build(
                &[
                    WindowStep {
                        model: &gad.model,
                        qubits: vec![0],
                        seam: Some(SeamSpec::uniform_rounds(ns, d)),
                    },
                    WindowStep {
                        model: &gad.model,
                        qubits: vec![0],
                        seam: None,
                    },
                ],
                vec![
                    SubgraphSpec::new(x_dets, &com, cur_off).bell(1, 0),
                    SubgraphSpec::new(z_dets, &com, cur_off).bell(0, 1),
                ],
            )
            .unwrap();
            let build_ms = t_b.elapsed().as_secs_f64() * 1e3;
            let v_sub = win.graph(0).unwrap().sparse().num_nodes();
            let e_sub = win.graph(0).unwrap().sparse().num_input_edges();

            // Generate `shots + 1` real noisy QEC segments via `apply_fast`
            let mut rng = ShotRng::new(0x5000 + d as u64);
            let mut st = LogicalState::zero(1);
            let mut raw_dets = Vec::with_capacity(shots + 1);
            let mut f_in = BitMask::ZERO;
            let t_s = Instant::now();
            for _ in 0..=shots {
                let k = gad.apply_fast(&mut st, &[0], &f_in, &mut rng).unwrap().0;
                f_in = k.syndrome;
                raw_dets.push(k.detectors);
            }
            let samp_us = t_s.elapsed().as_secs_f64() * 1e6 / (shots + 1) as f64;

            // Precompute prior frames & run true sliding-window carry loop to measure realistic
            // per-window defect extraction, `decode_pairs`, and `decode_edges` latencies.
            let mut priors = Vec::with_capacity(shots);
            priors.push(BitMask::ZERO);
            for i in 1..shots {
                priors.push(SeamSpec::uniform_round_parity(&raw_dets[i - 1], 0, ns, d));
            }
            let mut wsc = WindowMwpmScratch::new();
            let mut carried_per_shot: Vec<Vec<usize>> = Vec::with_capacity(shots);
            let mut sub0_defs: Vec<Vec<u32>> = Vec::with_capacity(shots);
            let mut sub1_defs: Vec<Vec<u32>> = Vec::with_capacity(shots);
            let mut carried = Vec::new();
            let mut comp = Vec::new();
            let mut next_carried = Vec::new();
            for i in 0..shots {
                carried_per_shot.push(carried.clone());
                win.extract_defects_into(
                    &[&raw_dets[i], &raw_dets[i + 1]],
                    &priors[i],
                    &carried,
                    0,
                    &mut wsc,
                )
                .unwrap();
                sub0_defs.push(wsc.defects(0).to_vec());
                sub1_defs.push(wsc.defects(1).to_vec());
                next_carried.clear();
                comp.clear();
                let _ = win.decode_subgraph(0, &mut wsc, &mut next_carried, &mut comp).unwrap();
                let _ = win.decode_subgraph(1, &mut wsc, &mut next_carried, &mut comp).unwrap();
                xtim_rs::open_port::xor_reduce_usize(&mut next_carried);
                std::mem::swap(&mut carried, &mut next_carried);
            }
            // Benchmark pure `extract_defects_into` with realistic carried defects.
            let t_e = Instant::now();
            for i in 0..shots {
                win.extract_defects_into(
                    &[&raw_dets[i], &raw_dets[i + 1]],
                    &priors[i],
                    &carried_per_shot[i],
                    0,
                    &mut wsc,
                )
                .unwrap();
            }
            let extr_us = t_e.elapsed().as_secs_f64() * 1e6 / shots as f64;

            let tot_defs: usize = sub0_defs.iter().map(Vec::len).sum::<usize>()
                + sub1_defs.iter().map(Vec::len).sum::<usize>();
            let avg_defs = tot_defs as f64 / (2 * shots) as f64;

            // Benchmark pure `decode_pairs` (X + Z)
            let g0 = win.graph(0).unwrap().sparse();
            let g1 = win.graph(1).unwrap().sparse();
            let mut msc = SparseMwpmScratch::default();
            let mut pairs = Vec::new();
            let mut chk = 0u64;
            let t_p = Instant::now();
            for i in 0..shots {
                chk ^= g0.decode_pairs(&sub0_defs[i], &mut msc, &mut pairs).unwrap();
                chk ^= g1.decode_pairs(&sub1_defs[i], &mut msc, &mut pairs).unwrap();
            }
            let pairs_us = t_p.elapsed().as_secs_f64() * 1e6 / shots as f64;

            // Benchmark full `WindowMwpmSet::decode_subgraph` (`decode_edges` + commit/carry, X + Z)
            carried.clear();
            let mut chk2 = 0u64;
            let t_ed = Instant::now();
            for i in 0..shots {
                win.extract_defects_into(
                    &[&raw_dets[i], &raw_dets[i + 1]],
                    &priors[i],
                    &carried,
                    0,
                    &mut wsc,
                )
                .unwrap();
                next_carried.clear();
                comp.clear();
                let (ox, _) = win.decode_subgraph(0, &mut wsc, &mut next_carried, &mut comp).unwrap();
                let (_, oz) = win.decode_subgraph(1, &mut wsc, &mut next_carried, &mut comp).unwrap();
                xtim_rs::open_port::xor_reduce_usize(&mut next_carried);
                std::mem::swap(&mut carried, &mut next_carried);
                chk2 ^= ox ^ oz;
            }
            let edges_plus_extr_us = t_ed.elapsed().as_secs_f64() * 1e6 / shots as f64;
            let edges_us = (edges_plus_extr_us - extr_us).max(0.0);
            let rec_pct = if edges_us > 1e-9 {
                100.0 * (edges_us - pairs_us).max(0.0) / edges_us
            } else {
                0.0
            };
            std::hint::black_box(chk ^ chk2);

            println!(
                "{d:4} | {p:6.1e} | {v_sub:5} | {comp_ms:8.1} | {build_ms:8.1} | {samp_us:8.2} | {extr_us:8.2} | {pairs_us:8.2} | {edges_us:8.2} | {rec_pct:6.1}% | {avg_defs:6.1}"
            );
            writeln!(
                csv,
                "R1_open_port_win,qec_d{d},{d},{p:.1e},{v_sub},{e_sub},{shots},{comp_ms:.2},{build_ms:.2},{samp_us:.3},{extr_us:.3},{pairs_us:.3},{edges_us:.3},{rec_pct:.2},{avg_defs:.2},both_XZ"
            )
            .unwrap();
        }
    }

    // ========================================================================
    // 2. Regime 1B & 2: Wide corridors (L=6), high-d (d=19, 25), & coupled non-CSS twists
    // ========================================================================
    println!("\n=== REGIME 1B/2: Wide Corridors (L=6), High-d (d=15..25), & Coupled Twist Graphs ===");
    println!(
        "{:>22} | {:>6} | {:>6} | {:>7} | {:>8} | {:>8} | {:>8} | {:>7} | {:>6}",
        "topology", "p", "V", "E", "build_ms", "pair_us", "edge_us", "rec_%", "defs"
    );
    let grid_cases: &[(&str, usize, usize, usize, bool, f64, usize)] = &[
        ("corridor_d7_L6", 7, 42, 14, false, 1e-3, 1500),
        ("corridor_d7_L6", 7, 42, 14, false, 3e-3, 800),
        ("corridor_d11_L6", 11, 66, 22, false, 1e-3, 600),
        ("corridor_d11_L6", 11, 66, 22, false, 3e-3, 300),
        ("square_d19", 19, 10, 38, false, 1e-3, 500),
        ("square_d19", 19, 10, 38, false, 3e-3, 300),
        ("square_d25", 25, 13, 50, false, 1e-3, 300),
        ("square_d25", 25, 13, 50, false, 3e-3, 150),
        ("twist_coupled_d7", 7, 7, 14, true, 1e-3, 2000),
        ("twist_coupled_d11", 11, 11, 22, true, 1e-3, 1000),
        ("twist_coupled_d15", 15, 15, 30, true, 1e-3, 400),
        ("twist_coupled_d15", 15, 15, 30, true, 3e-3, 200),
    ];
    for &(label, wx, wy, tr, twist, p, shots) in grid_cases {
        let tb = Instant::now();
        let (g, pe, _) = build_3d_grid_graph(wx, wy, tr, p, twist, false);
        let build_ms = tb.elapsed().as_secs_f64() * 1e3;
        let defs_all = sample_defects(&pe, g.num_nodes(), None, shots, 0x7777 ^ (wx as u64));
        let avg_defs = defs_all.iter().map(Vec::len).sum::<usize>() as f64 / shots as f64;
        let mut sc = SparseMwpmScratch::default();
        let mut pairs = Vec::new();
        let mut eids = Vec::new();
        let mut chk = 0u64;
        let tp = Instant::now();
        for defs in &defs_all {
            chk ^= g.decode_pairs(defs, &mut sc, &mut pairs).unwrap();
        }
        let pairs_us = tp.elapsed().as_secs_f64() * 1e6 / shots as f64;
        let te = Instant::now();
        for defs in &defs_all {
            chk ^= g.decode_edges(defs, &mut sc, &mut eids).unwrap();
        }
        let edges_us = te.elapsed().as_secs_f64() * 1e6 / shots as f64;
        let rec_pct = if edges_us > 1e-9 {
            100.0 * (edges_us - pairs_us).max(0.0) / edges_us
        } else {
            0.0
        };
        std::hint::black_box(chk);
        println!(
            "{label:>22} | {p:6.1e} | {:6} | {:7} | {build_ms:8.2} | {pairs_us:8.2} | {edges_us:8.2} | {rec_pct:6.1}% | {avg_defs:6.1}",
            g.num_nodes(),
            g.num_input_edges()
        );
        writeln!(
            csv,
            "R1B_R2_grid,{label},{wx},{p:.1e},{},{},{shots},0.0,{build_ms:.2},0.0,0.0,{pairs_us:.3},{edges_us:.3},{rec_pct:.2},{avg_defs:.2},twist={twist}",
            g.num_nodes(),
            g.num_input_edges()
        )
        .unwrap();
    }

    // ========================================================================
    // 3. Regime 3: Complementary-Gap (`w0` + `w1` naive vs D1+D3 thresholded) d2 = 7..15
    // ========================================================================
    println!("\n=== REGIME 3: Complementary-Gap Decoding (Naive vs D1+D3 Fast Gap, T = 0.5*g_empty) ===");
    println!(
        "{:>4} | {:>6} | {:>5} | {:>7} | {:>7} | {:>7} | {:>8} | {:>7} | {:>24}",
        "d2", "p", "V", "w0_us", "w1_us", "old_us", "fast_us", "speedup", "def_hist(0/1/2/3+%)"
    );
    for &(d2, p, shots) in &[
        (7usize, 5e-4, 10_000usize),
        (7, 1e-3, 10_000),
        (7, 2e-3, 5_000),
        (9, 1e-3, 5_000),
        (11, 1e-3, 4_000),
        (11, 2e-3, 2_000),
        (15, 1e-3, 2_000),
    ] {
        // 5-round grafted patch (~d2 * (d2/2) * 5 vertices per basis, matching GJS code2+code3!)
        let wy = d2.div_ceil(2);
        let (g, pe, v_obs_opt) = build_3d_grid_graph(d2, wy, 5, p, false, true);
        let v_obs = v_obs_opt.unwrap();
        let g_empty = g.dist_to_boundary(v_obs).unwrap();
        let d_obs: Vec<u64> = g
            .single_source_distances(v_obs)
            .unwrap()
            .into_iter()
            .map(|o| o.unwrap_or(u64::MAX / 4))
            .collect();
        let threshold = g_empty / 2;

        let defs_all = sample_defects(&pe, g.num_nodes(), Some(v_obs), shots, 0x9999 ^ (d2 as u64));
        let mut hist = [0usize; 4];
        for defs in &defs_all {
            hist[defs.len().min(3)] += 1;
        }
        let mut sc = SparseMwpmScratch::default();
        let mut pairs = Vec::new();
        let mut defs_obs = Vec::new();

        // Naive exact `w0` + `w1` (and record reference `(keep, obs)` per shot for exactness check).
        let mut ref_decisions: Vec<(bool, bool)> = Vec::with_capacity(shots);
        let mut w0_vals = Vec::with_capacity(shots);
        let t0 = Instant::now();
        for defs in &defs_all {
            w0_vals.push(g.decode_pairs(defs, &mut sc, &mut pairs).unwrap());
        }
        let w0_us = t0.elapsed().as_secs_f64() * 1e6 / shots as f64;
        let t1 = Instant::now();
        for (i, defs) in defs_all.iter().enumerate() {
            defs_obs.clear();
            defs_obs.extend_from_slice(defs);
            defs_obs.push(v_obs);
            let w1 = g.decode_pairs(&defs_obs, &mut sc, &mut pairs).unwrap();
            let w0 = w0_vals[i];
            let obs = w1 < w0;
            let keep = w1.abs_diff(w0) >= threshold;
            ref_decisions.push((keep, obs));
        }
        let w1_us = t1.elapsed().as_secs_f64() * 1e6 / shots as f64;
        let old_us = w0_us + w1_us;

        // Optimized D1 (0/1/2-defect shortcut) + D3 (`decode_pairs_bounded` with `cap = w0 + threshold`).
        let mut fast_decisions: Vec<(bool, bool)> = Vec::with_capacity(shots);
        let tf = Instant::now();
        for defs in &defs_all {
            let dec = match defs.len() {
                0 => (g_empty >= threshold, false),
                1 => {
                    let a = defs[0];
                    let w0 = g.dist_to_boundary(a).unwrap();
                    let w1 = d_obs[a as usize].min(g_empty + w0);
                    (w1.abs_diff(w0) >= threshold, w1 < w0)
                }
                2 => {
                    let (a, b) = (defs[0], defs[1]);
                    let dba = g.dist_to_boundary(a).unwrap();
                    let dbb = g.dist_to_boundary(b).unwrap();
                    let sum_b = dba + dbb;
                    let w0 = g.dist_between_bounded(a, b, sum_b, &mut sc).unwrap().unwrap_or(sum_b);
                    let w1 = (d_obs[a as usize] + dbb)
                        .min(d_obs[b as usize] + dba)
                        .min(g_empty + w0);
                    (w1.abs_diff(w0) >= threshold, w1 < w0)
                }
                _ => {
                    let w0 = g.decode_pairs(defs, &mut sc, &mut pairs).unwrap();
                    defs_obs.clear();
                    defs_obs.extend_from_slice(defs);
                    defs_obs.push(v_obs);
                    let cap = w0 + threshold;
                    match g.decode_pairs_bounded(&defs_obs, cap, &mut sc, &mut pairs).unwrap() {
                        BoundedMatch::AtLeast(_) => (true, false),
                        BoundedMatch::Exact(w1) => (w1.abs_diff(w0) >= threshold, w1 < w0),
                    }
                }
            };
            fast_decisions.push(dec);
        }
        let fast_us = tf.elapsed().as_secs_f64() * 1e6 / shots as f64;
        assert_eq!(
            fast_decisions, ref_decisions,
            "D1+D3 fast gap decoder mismatch vs naive exact at d2={d2}, p={p}"
        );
        let speedup = old_us / fast_us.max(1e-9);
        let hs = format!(
            "{:4.1}/{:4.1}/{:4.1}/{:4.1}%",
            100.0 * hist[0] as f64 / shots as f64,
            100.0 * hist[1] as f64 / shots as f64,
            100.0 * hist[2] as f64 / shots as f64,
            100.0 * hist[3] as f64 / shots as f64,
        );
        println!(
            "{d2:4} | {p:6.1e} | {:5} | {w0_us:7.2} | {w1_us:7.2} | {old_us:7.2} | {fast_us:8.2} | {speedup:6.1}x | {hs:>24}",
            g.num_nodes(),
        );
        writeln!(
            csv,
            "R3_gap,gap_d{d2},{d2},{p:.1e},{},{},{shots},0.0,0.0,0.0,0.0,{w0_us:.3},{fast_us:.3},0.0,{:.2},old_us={old_us:.3};speedup={speedup:.2}x;hist={hs}",
            g.num_nodes(),
            g.num_input_edges(),
            defs_all.iter().map(Vec::len).sum::<usize>() as f64 / shots as f64
        )
        .unwrap();
    }

    // ========================================================================
    // 4. Regime 4: Multi-Core Shot-Level Scaling (`std::thread::scope`, 0 deps)
    // ========================================================================
    println!("\n=== REGIME 4: Multi-Core Scaling (d=15 coupled twist & d2=11 fast gap) ===");
    let (g_tw, pe_tw, _) = build_3d_grid_graph(15, 15, 30, 1e-3, true, false);
    let defs_tw = sample_defects(&pe_tw, g_tw.num_nodes(), None, 4000, 0xABCD);
    for &n_threads in &[1usize, 4, 8] {
        let t0 = Instant::now();
        let total_chk: u64 = std::thread::scope(|s| {
            let chunk = defs_tw.len().div_ceil(n_threads);
            let mut handles = Vec::with_capacity(n_threads);
            for sl in defs_tw.chunks(chunk) {
                let gr = &g_tw;
                handles.push(s.spawn(move || {
                    let mut sc = SparseMwpmScratch::default();
                    let mut out = Vec::new();
                    let mut acc = 0u64;
                    for d in sl {
                        acc ^= gr.decode_edges(d, &mut sc, &mut out).unwrap();
                    }
                    acc
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).fold(0u64, |a, b| a ^ b)
        });
        std::hint::black_box(total_chk);
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        let kshots_s = defs_tw.len() as f64 / (wall_ms * 1.0);
        println!(
            "  twist_coupled_d15 (4000 shots) | threads={n_threads:2} | wall={wall_ms:6.2} ms | throughput={kshots_s:6.1} kshots/s"
        );
    }

    println!("\nWrote CSV -> target/decoder_bench_results.csv");
}
