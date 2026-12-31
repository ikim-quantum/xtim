//! End-to-end verification of `xdem 3` adoption across:
//! 1. `open_port`: `compile_open_port_v3` / `compile_open_port_v3_traced`, `FactoredPort`,
//!    `FactoredPortModel`, `FactoredPortGadget`, `single_fault_table`, `to_v2`, and refusal parity
//!    against legacy `xdem 2` (`compile_open_port` / `OpenPortModel`).
//! 2. `QueryV3` and `CausalModelV3` decoder workflows (`compose_sparse`, `law_sparse`,
//!    `fwd_cone_axes`, `fwd_cone_odd_cols`, `compile_traced`, step-by-step causal sampling).

use std::sync::Arc;

use xtim_rs::open_port::{
    compile_open_port, compile_open_port_traced, compile_open_port_v3, compile_open_port_v3_traced,
    CodeBlock, Contract, FactoredPortGadget, FactoredPortModel, FrameRegister, InstrumentCache,
    LogicalCircuit, LogicalState, OpenPortGadget, OpenPortModel, OpenPortSpec, ShotRng,
};
use xtim_rs::{CausalModelV3, QueryV3};

const C832_ENC: &str = "H 7\nCX 6 0 6 2 6 4\nCX 5 0 5 1 5 4\nCX 3 0 3 1 3 2\nCX 7 0 7 1 7 2 7 3 7 4 7 5 7 6\n";
const C832_IN: [usize; 3] = [6, 5, 3];
const C832_STABS: [&str; 5] = [
    "X0*X1*X2*X3*X4*X5*X6*X7",
    "Z0*Z1*Z2*Z3",
    "Z0*Z1*Z4*Z5",
    "Z0*Z2*Z4*Z6",
    "Z0*Z1*Z2*Z3*Z4*Z5*Z6*Z7",
];
const C832_DESTABS: [&str; 5] = ["Z7", "X0*X4", "X0*X2", "X0*X1", "X0*X3*X5*X6*X7"];
const C832_T: &str = "T 0 3 5 6\nT_DAG 1 2 4 7\n";

fn c832_code(with_stabs: bool) -> CodeBlock {
    let stabs: &[&str] = if with_stabs { &C832_STABS } else { &[] };
    let destabs: &[&str] = if with_stabs { &C832_DESTABS } else { &[] };
    CodeBlock::new(
        &["X0*X2*X4*X6", "X0*X1*X4*X5", "X0*X1*X2*X3"],
        &["Z6*Z7", "Z5*Z7", "Z3*Z7"],
        stabs,
        destabs,
    )
}

fn c832_spec(body: &str, ideal: &str, contract: Contract, input_frame: bool) -> OpenPortSpec {
    OpenPortSpec {
        k: 3,
        body: body.to_string(),
        ideal: LogicalCircuit::parse(ideal, 3).unwrap(),
        input_qubits: C832_IN.to_vec(),
        input_encoder: C832_ENC.to_string(),
        input_code: input_frame.then(|| c832_code(true)),
        input_frame,
        output_code: c832_code(contract == Contract::PauliFrame),
        contract,
    }
}

fn assert_factored_matches_v2(name: &str, spec: &OpenPortSpec) {
    let (v2, fm2) = compile_open_port_traced(spec).unwrap_or_else(|e| panic!("{name}: v2 compile failed: {e}"));
    let (v3, fm3) = compile_open_port_v3_traced(spec).unwrap_or_else(|e| panic!("{name}: v3 compile failed: {e}"));
    v3.validate(true).unwrap_or_else(|e| panic!("{name}: v3 validate failed: {e}"));

    assert_eq!(v3.port, v2.port, "{name}: PortMeta mismatch between v2 and v3");
    assert_eq!(v3.n_in, v2.n_in, "{name}: n_in mismatch");
    assert_eq!(fm3.faults.len(), fm2.faults.len(), "{name}: fault provenance count mismatch");

    // Check to_v2 lowering produces identical PortMeta and valid OpenPortModel.
    let lowered_v2 = v3.to_v2().unwrap();
    assert_eq!(lowered_v2.port, v2.port);
    let _m_low = OpenPortModel::new(lowered_v2).unwrap();

    // Check single_fault_table(false) and (true) have identical total branch distributions.
    let m2 = OpenPortModel::new(v2.clone()).unwrap();
    let m3 = FactoredPortModel::new(v3.clone()).unwrap();
    for twirl in [false, true] {
        let t2 = m2.single_fault_table(twirl).unwrap();
        let t3 = m3.single_fault_table(twirl).unwrap();
        let agg = |tab: &[xtim_rs::open_port::FaultBranch]| {
            let mut map = std::collections::BTreeMap::new();
            for b in tab {
                let lkey = b.logical.map(|p| (p.x, p.z, p.phase));
                *map.entry((b.detectors.clone(), b.syndrome.clone(), lkey, b.is_rotating)).or_insert(0.0f64) += b.prob;
            }
            map
        };
        let a2 = agg(&t2);
        let a3 = agg(&t3);
        assert_eq!(a2.len(), a3.len(), "{name} (twirl={twirl}): branch support size mismatch");
        for (k, &p2) in &a2 {
            let p3 = a3.get(k).copied().unwrap_or(0.0);
            assert!(
                (p2 - p3).abs() < 1e-11,
                "{name} (twirl={twirl}): branch {k:?} prob diff v2={p2} vs v3={p3}"
            );
        }
    }

    // Check exact conditional instrument parity on matching physical fault subsets!
    let mut map3 = std::collections::HashMap::new();
    for bf in &fm3.faults {
        map3.insert((bf.site, bf.pauli.clone()), bf.line);
    }
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for i in 0..v2.n_in {
        pairs.push((i, i));
    }
    for bf2 in &fm2.faults {
        let l3 = map3.get(&(bf2.site, bf2.pauli.clone())).expect("fault missing in v3 fault map");
        match (bf2.line, *l3) {
            (Some(a), Some(b)) => pairs.push((a, b)),
            (None, None) => {}
            other => panic!("{name}: triviality mismatch {other:?}"),
        }
    }

    // Build a deterministic generic input state on `k` logical qubits.
    let dim = 1usize << spec.k;
    let mut amps = Vec::with_capacity(dim);
    let mut norm2 = 0.0;
    for idx in 0..dim {
        let re = (idx as f64 * 1.37 + 0.5).cos() + 0.3;
        let im = (idx as f64 * 0.91 - 0.2).sin() * 0.7;
        norm2 += re * re + im * im;
        amps.push(xtim_rs::open_port::Cx::new(re, im));
    }
    let inv = 1.0 / norm2.sqrt();
    for a in &mut amps {
        *a = *a * inv;
    }
    let init = LogicalState::from_amps(amps).unwrap();
    let qubits: Vec<usize> = (0..spec.k).collect();

    let mut qsc = m3.query.scratch();
    let mut cache2 = InstrumentCache::default();
    let mut cache3 = InstrumentCache::default();
    let mut key2 = Vec::new();
    let mut key3 = Vec::new();

    for step in 0..pairs.len().min(20) {
        let mut l2 = vec![pairs[step].0];
        let mut l3 = vec![pairs[step].1 as u32];
        if step + 1 < pairs.len() {
            l2.push(pairs[(step * 3 + 1) % pairs.len()].0);
            l3.push(pairs[(step * 3 + 1) % pairs.len()].1 as u32);
        }
        l2.sort_unstable();
        l2.dedup();
        l3.sort_unstable();
        l3.dedup();

        let c2 = m2.compose(&l2);
        let inst2 = m2.instrument_cached(&c2, &mut cache2, &mut key2).unwrap();
        let inst3 = m3.instrument_for(&l3, &mut qsc, &mut cache3, &mut key3).unwrap();

        let check_branches = |inst: &xtim_rs::open_port::ShotInstrument| {
            let mut st = init.clone();
            st.apply_circuit(&spec.ideal, &qubits);
            let proj = inst.project_all(&st.amps, &qubits);
            let mut dist = std::collections::BTreeMap::new();
            let rw = (inst.rho() + 63) / 64;
            for nu_i in 0u64..(1u64 << inst.rho().min(12)) {
                let mut nu = vec![0u64; rw.max(1)];
                nu[0] = nu_i;
                let g = inst.g_all(&nu);
                let mut pr = 0.0f64;
                for (lam, gv) in g.iter().enumerate() {
                    if let Some(gc) = gv {
                        let pnorm2: f64 = proj[lam].iter().map(|a| a.norm_sqr()).sum();
                        pr += gc.norm_sqr() * pnorm2;
                    }
                }
                if pr > 1e-14 {
                    let mut branch = vec![xtim_rs::open_port::Cx::ZERO; st.amps.len()];
                    let ok = inst.apply_branch(&nu, &proj, &mut branch, &qubits).unwrap();
                    let entry = dist.entry(ok).or_insert((0.0f64, branch));
                    entry.0 += pr;
                }
            }
            dist
        };
        let d2 = check_branches(&inst2);
        let d3 = check_branches(&inst3);
        assert_eq!(d2.len(), d3.len(), "{name}: instrument outcome support mismatch on step {step}");
        for (ok, (p2, st2)) in &d2 {
            let (p3, st3) = d3.get(ok).unwrap_or_else(|| panic!("{name}: missing outcome {ok:?} on step {step}"));
            assert!(
                (p2 - p3).abs() < 1e-11,
                "{name}: outcome {ok:?} prob mismatch v2={p2} vs v3={p3} on step {step}"
            );
            let fid = LogicalState::from_amps(st2.clone()).unwrap().fidelity(st3);
            assert!(
                (fid - 1.0).abs() < 1e-11,
                "{name}: outcome {ok:?} post-state fidelity {fid} != 1.0 on step {step}"
            );
        }
    }

    // Smoke-test FactoredPortGadget execution (including FrameRegister if PauliFrame).
    let mut g3 = FactoredPortGadget::new(Arc::new(m3), 12345).unwrap();
    let mut rng = ShotRng::new(999);
    let mut st = init.clone();
    if spec.contract == Contract::PauliFrame && spec.input_frame {
        let mut fr = FrameRegister::new(vec![v3.port.syndrome.len()]).unwrap();
        for _ in 0..8 {
            let in_f = fr.gather(&[0]).unwrap();
            let out = g3.apply(&mut st, &qubits, Some(&in_f), &mut rng).unwrap();
            fr.scatter(&[0], &out.key.syndrome).unwrap();
            assert!((st.norm_sqr() - 1.0).abs() < 1e-11, "{name}: state unnormalized");
        }
    } else {
        for _ in 0..8 {
            let out = g3.apply(&mut st, &qubits, None, &mut rng).unwrap();
            assert!((st.norm_sqr() - 1.0).abs() < 1e-11, "{name}: state unnormalized");
            let _ = out.odd_axes;
        }
    }
    let _ = OpenPortGadget::new(v2, 12345).unwrap();
}

#[test]
fn open_port_v3_bare_t_and_ccz_and_ccx_parity() {
    let t_spec = OpenPortSpec {
        k: 1,
        body: "X_ERROR(0.04) 0\nT 0\nZ_ERROR(0.03) 0\n".into(),
        ideal: LogicalCircuit::parse("T 0", 1).unwrap(),
        input_qubits: vec![0],
        input_encoder: String::new(),
        input_code: None,
        input_frame: false,
        output_code: CodeBlock::bare(&[0]),
        contract: Contract::CleanLogical,
    };
    assert_factored_matches_v2("bare_t", &t_spec);

    let ccz_spec = OpenPortSpec {
        k: 3,
        body: "DEPOLARIZE1(0.03) 0\nX_ERROR(0.04) 1\nCORRELATED_ERROR(0.02) X0 X2\nCCZ 0 1 2\nZ_ERROR(0.02) 0 1 2\n".into(),
        ideal: LogicalCircuit::parse("CCZ 0 1 2", 3).unwrap(),
        input_qubits: vec![0, 1, 2],
        input_encoder: String::new(),
        input_code: None,
        input_frame: false,
        output_code: CodeBlock::bare(&[0, 1, 2]),
        contract: Contract::CleanLogical,
    };
    assert_factored_matches_v2("bare_ccz", &ccz_spec);

    let ccx_spec = OpenPortSpec {
        k: 3,
        body: "X_ERROR(0.03) 0\nY_ERROR(0.02) 1\nZ_ERROR(0.03) 2\nCCX 0 1 2\nX_ERROR(0.02) 2\n".into(),
        ideal: LogicalCircuit::parse("H 2\nCCZ 0 1 2\nH 2", 3).unwrap(),
        input_qubits: vec![0, 1, 2],
        input_encoder: String::new(),
        input_code: None,
        input_frame: false,
        output_code: CodeBlock::bare(&[0, 1, 2]),
        contract: Contract::CleanLogical,
    };
    assert_factored_matches_v2("bare_ccx", &ccx_spec);
}

#[test]
fn open_port_v3_encoded_c832_transversal_ccz_pauli_frame_and_refusals() {
    let extraction: String = C832_STABS
        .iter()
        .map(|s| format!("MPP(0.01) {s}\nDETECTOR rec[-1]\n"))
        .collect();
    let body = format!(
        "REPEAT 2 {{\nDEPOLARIZE1(0.01) 0 3\nDEPOLARIZE2(0.02) 1 2 4 5\n}}\n{C832_T}X_ERROR(0.03) 6 7\n{extraction}"
    );
    // 1. [[8,3,2]] transversal CCZ with CleanLogical, PauliFrame (no input frame), and PauliFrame + input_frame!
    let spec_clean = c832_spec(&body, "CCZ 0 1 2", Contract::CleanLogical, false);
    assert_factored_matches_v2("c832_clean", &spec_clean);

    let spec_pf = c832_spec(&body, "CCZ 0 1 2", Contract::PauliFrame, false);
    assert_factored_matches_v2("c832_pauli_frame", &spec_pf);

    let spec_pf_in = c832_spec(&body, "CCZ 0 1 2", Contract::PauliFrame, true);
    assert_factored_matches_v2("c832_pauli_frame_with_input", &spec_pf_in);

    // 2. Refusal parity: wrong ideal promise V = I instead of CCZ 0 1 2 must be rejected by BOTH v2 and v3!
    let bad_ideal = c832_spec(&body, "I", Contract::CleanLogical, false);
    assert!(compile_open_port(&bad_ideal).is_err());
    assert!(compile_open_port_v3(&bad_ideal).is_err());

    // 3. Refusal parity: negative sign ideal promise (X flips Z_0 -> -Z_0!) rejected by BOTH v2 and v3!
    let bad_sign = OpenPortSpec {
        k: 1,
        body: "X 0\nT 0\n".into(),
        ideal: LogicalCircuit::parse("T 0", 1).unwrap(),
        input_qubits: vec![0],
        input_encoder: String::new(),
        input_code: None,
        input_frame: false,
        output_code: CodeBlock::bare(&[0]),
        contract: Contract::CleanLogical,
    };
    assert!(compile_open_port(&bad_sign).is_err());
    assert!(compile_open_port_v3(&bad_sign).is_err());

    // 4. Refusal parity: unmeasured coherent syndrome residual under PauliFrame (omit syndrome extraction!)
    let bad_pf = c832_spec(&format!("X_ERROR(0.02) 0\n{C832_T}"), "CCZ 0 1 2", Contract::PauliFrame, false);
    assert!(compile_open_port(&bad_pf).is_err());
    assert!(compile_open_port_v3(&bad_pf).is_err());
}

#[test]
fn causal_v3_and_query_v3_decoder_workflow_parity() {
    let stim = "\
        R 0 1 2 3 4
        H 0 1 2
        Z_ERROR(0.03) 0 1 2
        X_ERROR(0.03) 0 1 2
        H 3 4
        CX 3 0
        CX 3 1
        CX 4 1
        CX 4 2
        H 3 4
        M 3 4
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        X_ERROR(0.25) 0 1
        CCZ 0 1 2
        Z_ERROR(0.02) 0 1 2
        CCZ 0 1 2
        H 0 1 2
        M 0 1 2
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    ";
    let cm = CausalModelV3::compile_traced(stim).unwrap();
    assert_eq!(cm.num_detectors(), 4);
    assert_eq!(cm.num_observables(), 1);
    assert_eq!(cm.num_handles(), 2);
    assert!(!cm.faults.is_empty());

    let q = cm.query();
    let mut sc = cm.query_scratch();
    let untwisted: usize = (0..q.num_lines()).filter(|&l| q.is_untwisted(l)).count();
    assert!(untwisted > 0);
    for a in 0..q.num_axes() {
        let _img = q.axis_image(a);
    }
    let mut cone = Vec::new();
    let mut cols = Vec::new();
    for k in 0..q.num_fwd() {
        q.fwd_cone_axes(k as u32, &mut sc, &mut cone).unwrap();
        q.fwd_cone_odd_cols(k as u32, &mut sc, &mut cols).unwrap();
        for &(a, e) in &cone {
            if e & 1 != 0 {
                for &c in q.axis_image(a as usize) {
                    assert!(cols.binary_search(&c).is_ok());
                }
            }
        }
    }
    let mut pos = xtim_rs::rng::block_pos(77, xtim_rs::rng::TAG_NOISE, 0);
    let mut noise = Vec::new();
    for sh in 0..64u64 {
        cm.sample_noise(&mut pos, &mut noise);
        let mut shot = cm.shot(&noise, 1000 + sh);
        shot.advance(2).unwrap();
        let mut fired_handles = Vec::new();
        if shot.bit(0) {
            fired_handles.push(0u32);
        }
        if shot.bit(1) {
            fired_handles.push(1u32);
        }
        shot.fire(&fired_handles).unwrap();
        shot.finish().unwrap();
        assert_eq!(shot.rebuilds(), 0);
        shot.check_against_law().unwrap();

        let present = shot.present_lines();
        let sl = cm.law_sparse(&present, &mut sc).unwrap();
        let rl = cm.f.law_ref(&present).unwrap();
        assert_eq!(sl.to_dense_law(), rl);
        let revealed_cols: Vec<u32> = (0..5).filter(|&j| shot.bit(j)).map(|j| j as u32).collect();
        assert!(sl.contains(&revealed_cols));
    }

    let owned = QueryV3::new(cm.f.clone());
    let mut osc = owned.scratch();
    assert_eq!(owned.law_sparse(&[0], &mut osc).unwrap(), cm.law_sparse(&[0], &mut sc).unwrap());
}

#[test]
fn fast_fwd_contraction_fusion_and_eta2_causal_transitions() {
    use xtim_rs::xdem3::{Csr, FactoredXdem, SparseComposed, SparseLaw, NONE};

    // Hand-crafted FactoredXdem exercising:
    // - F0 -> {F1, F2} -> F3 (diamond: F3 = F1 ^ F2 cancels to 0 when F0 fires alone!)
    // - F4 -> F5 (single-parent fusion): both control +Q0 (fuses to e=2) and +Q1/-Q1 (cancels to 0)
    // - F4 also fans out to 4 distinct rot nodes F6, F7, F8, F9 (overflow > 3 children)
    // - F6 carries 2 distinct axes Q0 and Q2 (overflow > 1 rot)
    // - 5 lines covering all combinations and all 16 (old_eta -> new_eta) transitions on Q0..Q3.
    let mut ax_img = Csr::new();
    ax_img.push_row(&[0, 1]); // Q0
    ax_img.push_row(&[1, 2]); // Q1
    ax_img.push_row(&[2, 3]); // Q2
    ax_img.push_row(&[3, 4]); // Q3
    let mut ax_g = Csr::new();
    ax_g.push_row(&[0]);
    ax_g.push_row(&[1]);
    ax_g.push_row(&[2]);
    ax_g.push_row(&[3]);
    let mut ax_h = Csr::new();
    for _ in 0..4 {
        ax_h.push_row(&[]);
    }

    // F0..F9:
    // F0: source
    // F1: source, F2 = F0 ^ F1, F3 = F0 ^ F2 (wait: F3 = F0 ^ (F0 ^ F1) = F1 -> F0 cancels on F3!)
    // F4: source (entry for line 1)
    // F5 = F4 ^ F10 (Wait: single-parent fusion requires F5 only reachable from F4! Use F_zero source F10 untouched by lines: F5 = F4 ^ F10)
    // Let's keep topological order strictly c > parent:
    // 0: F0 (source, entry of line 0)
    // 1: F1 (source, untouched zero node)
    // 2: F2 = F0 ^ F1 (non-rot, fanout 1 -> F3)
    // 3: F3 = F0 ^ F2 (rot +Q3: F0 -> F3 and F0 -> F2 -> F3 CANCEL mod 2!)
    // 4: F4 (source, entry of line 1)
    // 5: F5 = F4 ^ F1 (single-parent child of F4, not direct entry -> FUSES into F4! adds +Q0 and -Q1)
    // 6: F6 = F4 ^ F1 (Wait: if F6 also has in_deg==1 from F4, it fuses too! Add source F11 as entry of line 2 and F6 = F4 ^ F11 so in_deg[F6]==2!)
    // Let's lay out nodes 0..13 cleanly:
    //  0: src (line 0)
    //  1: src (unused zero)
    //  2: src (line 2)
    //  3: F0 ^ F1 (non-rot)
    //  4: F0 ^ F3 (rot +Q3; F0 cancels!)
    //  5: src (line 1)
    //  6: F5 ^ F1 (single-parent of F5 -> fuses into F5! rots: +Q0, -Q1)
    //  7: F5 ^ F2 (in_deg 2 -> kept! rots: +Q0, +Q2)
    //  8: F5 ^ F2 (in_deg 2 -> kept! rots: +Q1)
    //  9: F5 ^ F2 (in_deg 2 -> kept! rots: -Q2)
    // 10: F5 ^ F2 (in_deg 2 -> kept! rots: +Q3; F5 now has 4 kept children 7,8,9,10 -> overflow fan!)
    // 11: src (line 3 -> direct +Q0 so we can step Q0 by +1)
    // 12: src (line 4 -> direct -Q0 so we can step Q0 by -1 / +3)
    let f_def = vec![
        [NONE, NONE], // 0
        [NONE, NONE], // 1
        [NONE, NONE], // 2
        [0, 1],       // 3
        [0, 3],       // 4
        [NONE, NONE], // 5
        [5, 1],       // 6 (fuses into 5)
        [5, 2],       // 7
        [5, 2],       // 8
        [5, 2],       // 9
        [5, 2],       // 10
        [NONE, NONE], // 11
        [NONE, NONE], // 12
    ];
    // Rots:
    // F4: +Q3
    // F5: +Q0, +Q1 (fuses with F6's +Q0, -Q1 -> net F5 has Q0:+2, Q1:0 dropped!)
    // F6: +Q0, -Q1
    // F7: +Q0, +Q2 (2 distinct axes -> overflow rot_pool!)
    // F8: +Q1
    // F9: -Q2
    // F10: +Q3
    // F11: +Q0
    // F12: -Q0
    let rot_ctrl = vec![4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12];
    let rot_axis = vec![3, 0, 1, 0, 1, 0, 2, 1, 2, 3, 0, 0];
    let rot_neg = vec![0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1];

    let mut l_flip = Csr::new();
    l_flip.push_row(&[0]);    // line 0
    l_flip.push_row(&[1, 4]); // line 1
    l_flip.push_row(&[2]);    // line 2
    l_flip.push_row(&[]);     // line 3
    l_flip.push_row(&[3]);    // line 4
    let mut l_f = Csr::new();
    l_f.push_row(&[0]);       // line 0: diamond cancels on F4!
    l_f.push_row(&[5]);       // line 1: fused F5 (+2 Q0) + 4 overflow children
    l_f.push_row(&[2]);       // line 2: hits F7, F8, F9, F10
    l_f.push_row(&[11]);      // line 3: +1 Q0
    l_f.push_row(&[12, 5]);   // line 4: multi-entry line (-1 Q0 + F5)
    let mut l_b = Csr::new();
    for _ in 0..5 {
        l_b.push_row(&[]);
    }

    let fx = FactoredXdem {
        d: 4,
        o: 1,
        r: 4,
        m: 0,
        tc: 0,
        rtc: 0,
        nf: f_def.len(),
        nb: 0,
        ax_par: vec![[NONE; 3]; 4],
        ax_sign: vec![0, 1, 0, 1],
        ax_xf: vec![NONE; 4],
        ax_xb: vec![NONE; 4],
        ax_img,
        ax_g,
        ax_h,
        f_def,
        b_def: Vec::new(),
        rot_axis,
        rot_ctrl,
        rot_neg,
        line_p: vec![0.1, 0.1, 0.1, 0.1, 0.1],
        line_ext: vec![0, 1, 2, 3, 4],
        l_flip,
        l_f,
        l_b,
    };

    let cm = CausalModelV3::new(fx.clone());
    let q = cm.query();
    let mut sc = cm.query_scratch();
    let mut comp = SparseComposed::default();
    let mut sl = SparseLaw::default();

    // 1. Exhaustive compose_sparse_into & law_sparse_into parity over all 2^5 = 32 subsets + duplicates.
    for mask in 0..32u32 {
        let mut lines: Vec<u32> = (0..5).filter(|&i| (mask >> i) & 1 != 0).collect();
        q.compose_sparse_into(&lines, &mut sc, &mut comp).unwrap();
        let cref = fx.compose_ref(&lines).unwrap();
        let exp_eta: Vec<(u32, u8)> = cref
            .eta
            .iter()
            .enumerate()
            .filter(|&(_, &e)| e != 0)
            .map(|(a, &e)| (a as u32, e))
            .collect();
        assert_eq!(comp.flips, cref.flips, "flips mismatch for mask {mask}");
        assert_eq!(comp.eta, exp_eta, "eta mismatch for mask {mask}");
        q.law_sparse_into(&lines, &mut sc, &mut sl).unwrap();
        assert_eq!(sl.to_dense_law(), fx.law_ref(&lines).unwrap(), "law mismatch for mask {mask}");

        // Also check duplicates cancel mod 2
        if let Some(&first) = lines.first() {
            lines.push(first);
            lines.push(first);
            q.compose_sparse_into(&lines, &mut sc, &mut comp).unwrap();
            assert_eq!(comp.flips, cref.flips);
            assert_eq!(comp.eta, exp_eta);
        }
    }

    // 2. Check fwd_cone_axes on every raw node 0..nf (lazy raw_fwd path).
    let mut cone = Vec::new();
    for k in 0..fx.nf as u32 {
        q.fwd_cone_axes(k, &mut sc, &mut cone).unwrap();
        if k == 0 {
            // Diamond cancels completely!
            assert!(cone.is_empty(), "F0 diamond should cancel to empty cone, got {cone:?}");
        }
    }

    // 3. Exhaustive CausalShotV3 transition check across ALL pairs (init_mask, delta_mask) in 0..32 x 0..32:
    // covers every possible (old_eta -> new_eta) transition in {0,1,2,3}^2 including fold_even2
    // transitions into/out of eta==2, duplicate init lines, and full law verification!
    let mut shot = cm.shot(&[], 1);
    for init_mask in 0..32u32 {
        let mut init_lines: Vec<u32> = (0..5).filter(|&i| (init_mask >> i) & 1 != 0).collect();
        if init_mask & 1 != 0 {
            // Duplicate line 0 twice (3x = odd) and line 3 twice (cancels if absent)
            init_lines.push(0);
            init_lines.push(0);
            init_lines.push(3);
            init_lines.push(3);
        }
        for delta_mask in 0..32u32 {
            let delta_lines: Vec<u32> = (0..5).filter(|&i| (delta_mask >> i) & 1 != 0).collect();
            shot.restart(&init_lines, ((init_mask as u64) << 8) | delta_mask as u64);
            // Toggle delta_lines before advancing (tests 0->2, 2->0, 2->1, 1->2, 2->3, 3->2, etc.)
            shot.fire_lines(&delta_lines);
            let expected_mask = init_mask ^ delta_mask;
            let exp_lines: Vec<u32> = (0..5).filter(|&i| (expected_mask >> i) & 1 != 0).collect();
            let cref = fx.compose_ref(&exp_lines).unwrap();
            for a in 0..4 {
                assert_eq!(
                    shot.eta(a),
                    cref.eta[a],
                    "eta[{a}] mismatch after init={init_mask:#b} delta={delta_mask:#b}"
                );
            }
            shot.finish().unwrap();
            shot.check_against_law().unwrap();
        }
    }

    // 4. Out-of-order toggle triggering rebuild() across eta==2 transitions:
    // Start with line 1 (eta[0] = 3 on Q0? Actually F5 gives +2 and F7 gives +1 => eta[0]=3; line 1+3 gives eta[0]=0; line 1+4 gives eta[0]=2)
    // Reveal 0 bits? No, reveal bit 0, then toggle line 3 and line 3 again (canceling) -> rebuild must succeed!
    shot.restart(&[1, 4], 999); // net: F5 cancels, line 4 has F12 (-1 Q0) and flip 3; eta[0] = 3
    shot.advance(2).unwrap();
    // Toggle line 3 twice (goes 3->0->3, touching min_col[0]=0 < cur=2 -> sets prefix_dirty, rebuild succeeds!)
    shot.toggle_line(3);
    shot.toggle_line(3);
    shot.finish().unwrap();
    assert_eq!(shot.rebuilds(), 1);
    shot.check_against_law().unwrap();
}

#[test]
fn ccz_gate_recs_short_compose_and_advance_forced() {
    use xtim_rs::xdem3::{compile::option_a_table, NONE};
    use xtim_rs::{CausalModelV3, QueryV3, SparseComposed, SparseLaw};

    // 1. Pure-CCZ circuit exercising:
    //    - rank-0 CCZ pair (all legs unreachable -> [NONE, NONE, NONE])
    //    - rank-1 CCZ pair (Option A -> 1 distinct leg)
    //    - rank-2 CCZ where a later rank-3 CCZ introduces the missing 7th axis
    //    - rank-3 CCZ (all 3 legs faultable -> 4-rot in standard compose, 3-rot in compose_short)
    //    Paired CCZs cancel noiselessly so all H;M detectors are deterministic.
    let stim_pure = "
        H 0 1 2 3 4 5 6 7 8
        # Unreachable CCZ pair (no prior X errors on 6,7,8)
        CCZ 6 7 8
        CCZ 6 7 8
        # Rank-1 CCZ pair on 3,4,5 (only leg 3 faultable before first CCZ; X_ERROR(0.02) between)
        X_ERROR(0.05) 3
        CCZ 3 4 5
        Z_ERROR(0.02) 4
        CCZ 3 4 5
        # Rank-2 CCZ on 0,1,2 (only legs 0 and 1 faultable before first CCZ; Z2 introduced by later CCZ!)
        X_ERROR(0.04) 0 1
        CCZ 0 1 2
        # Make leg 2 faultable too -> second CCZ is rank-3 and introduces Z2, Z0Z2, Z1Z2, Z0Z1Z2
        X_ERROR(0.03) 2
        X_ERROR(0.25) 0 1 2
        CCZ 0 1 2
        H 0 1 2 3 4 5 6 7 8
        M 0 1 2 3 4 5 6 7 8
        DETECTOR rec[-9]
        DETECTOR rec[-8]
        DETECTOR rec[-7]
        DETECTOR rec[-6]
        DETECTOR rec[-5]
        DETECTOR rec[-4]
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    ";
    let cm = CausalModelV3::compile(stim_pure).unwrap();
    assert_eq!(cm.gates.len(), 6, "expected 6 CCZ GateRecs in circuit order");
    assert_eq!(cm.gates[0].leg, [NONE; 3], "unreachable CCZ should have all NONE legs");
    assert_eq!(cm.gates[1].leg, [NONE; 3], "unreachable CCZ should have all NONE legs");
    assert_ne!(cm.gates[2].leg[0], NONE);
    assert_eq!(cm.gates[2].leg[1], NONE);
    assert_eq!(cm.gates[2].leg[2], NONE);
    assert_ne!(cm.gates[4].leg[0], NONE);
    assert_ne!(cm.gates[4].leg[1], NONE);
    assert_eq!(cm.gates[4].leg[2], NONE);
    // Gate 4's Z2 axis (v=4) was introduced by Gate 5 (later gate!) and must be resolved!
    assert_ne!(cm.gates[4].ax[4], NONE, "later CCZ axis must be resolved on earlier gate");
    assert!(cm.gates[5].leg.iter().all(|&l| l != NONE));
    assert!(cm.gates[5].ax[1..8].iter().all(|&a| a != NONE));

    // Compare standard compose_sparse_into, direct pure-CCZ compose_short_into, delta-rewrite
    // QueryV3::with_gates compose_short_into, AND manual GateRec + option_a_table() reconstruction!
    let q = cm.query();
    let q_delta = QueryV3::with_gates(cm.f.clone(), cm.gates.clone());
    let mut sc = cm.query_scratch();
    let mut sc_d = q_delta.scratch();
    let mut c_std = SparseComposed::default();
    let mut c_short = SparseComposed::default();
    let mut c_delta = SparseComposed::default();
    let mut l_std = SparseLaw::default();
    let mut l_short = SparseLaw::default();
    let opt = option_a_table();

    let nl = cm.num_lines();
    assert!(nl <= 16);
    let mut saw_shorter = false;
    for mask in 0..(1u32 << nl) {
        let lines: Vec<u32> = (0..nl as u32).filter(|&i| (mask >> i) & 1 != 0).collect();
        q.compose_sparse_into(&lines, &mut sc, &mut c_std).unwrap();
        q.compose_short_into(&lines, &mut sc, &mut c_short).unwrap();
        q_delta.compose_short_into(&lines, &mut sc_d, &mut c_delta).unwrap();

        assert_eq!(c_short.flips, c_std.flips);
        assert_eq!(c_delta, c_short, "delta-rewrite short compose must match pure-CCZ direct mode");
        if c_short.eta.len() < c_std.eta.len() {
            saw_shorter = true;
        }

        // Verify laws match exactly!
        q.law_of_composed_into(&c_std, &mut sc, &mut l_std).unwrap();
        q.law_of_composed_into(&c_short, &mut sc, &mut l_short).unwrap();
        assert_eq!(l_short, l_std, "short-form law != standard law for mask {mask:#b}");

        // Cross-check manual GateRec + option_a_table() reconstruction via compose_ref().fv
        let fv = cm.f.compose_ref(&lines).unwrap().fv;
        let mut acc = vec![0u8; cm.num_axes()];
        for g in &cm.gates {
            let mut h = 0usize;
            for j in 0..3 {
                if g.leg[j] != NONE && fv[g.leg[j] as usize] != 0 {
                    h |= 1 << j;
                }
            }
            if h == 0 {
                continue;
            }
            let all_even = (1..8usize).filter(|v| (v & h).count_ones() % 2 == 0).all(|v| g.ax[v] != NONE);
            if all_even {
                for v in (1..8usize).filter(|v| (v & h).count_ones() % 2 == 0) {
                    let a = g.ax[v] as usize;
                    let d = if (opt[h][v] < 0) ^ g.neg[v] { 3 } else { 1 };
                    acc[a] = (acc[a] + d) & 3;
                }
            } else {
                for v in (1..8usize).filter(|v| (v & h).count_ones() % 2 == 1) {
                    let a = g.ax[v] as usize;
                    let d = if (v.count_ones() % 2 == 0) ^ g.neg[v] { 3 } else { 1 };
                    acc[a] = (acc[a] + d) & 3;
                }
            }
        }
        let exp_eta: Vec<(u32, u8)> = acc
            .iter()
            .enumerate()
            .filter(|&(_, &e)| e != 0)
            .map(|(a, &e)| (a as u32, e))
            .collect();
        assert_eq!(c_short.eta, exp_eta, "compose_short_into != manual GateRec for mask {mask:#b}");
    }
    assert!(saw_shorter, "expected short form to reduce axis count on rank-3 CCZ single-leg faults");

    // 2. Mixed CCZ + T + T_DAG + CS + CS_DAG circuit (including partial and full crot cancellation!):
    //    `compose_short_into` must preserve non-CCZ gates and exact cancellations!
    let stim_mixed = "
        H 0 1 2
        X_ERROR(0.05) 0 1 2
        CCZ 0 1 2
        T_DAG 0
        T 1
        CS 1 2
        X_ERROR(0.03) 0 1 2
        CS_DAG 1 2
        T_DAG 1
        T 0
        CCZ 0 1 2
        H 0 1 2
        M 0 1 2
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    ";
    let cm_mix = CausalModelV3::compile(stim_mixed).unwrap();
    let q_mix = cm_mix.query();
    let mut sc_mix = cm_mix.query_scratch();
    let nl_mix = cm_mix.num_lines();
    for mask in 0..(1u32 << nl_mix) {
        let lines: Vec<u32> = (0..nl_mix as u32).filter(|&i| (mask >> i) & 1 != 0).collect();
        q_mix.compose_sparse_into(&lines, &mut sc_mix, &mut c_std).unwrap();
        q_mix.compose_short_into(&lines, &mut sc_mix, &mut c_short).unwrap();
        q_mix.law_of_composed_into(&c_std, &mut sc_mix, &mut l_std).unwrap();
        q_mix.law_of_composed_into(&c_short, &mut sc_mix, &mut l_short).unwrap();
        assert_eq!(l_short, l_std, "mixed CCZ+T+CS short-form law mismatch on mask {mask:#b}");
    }

    // 3. CausalShotV3::advance_forced lockstep + impossible-outcome rejection (both plain & determined).
    let d = cm.num_detectors();
    let n = d + cm.num_observables();
    let mut pos = xtim_rs::rng::block_pos(314, 1, 0);
    let mut nz = Vec::new();
    let mut s_ref = cm.shot(&[], 1);
    let mut s_chk = cm.shot(&[], 2);
    for sh in 0..40u64 {
        cm.sample_noise(&mut pos, &mut nz);
        s_ref.restart(&nz, 100 + sh);
        s_chk.restart(&nz, 9000 + sh);
        s_ref.advance(4).unwrap();
        s_chk.advance_forced(4, &|j| s_ref.bit(j)).unwrap();
        if sh % 2 == 0 {
            s_ref.fire(&[0]).unwrap();
            s_chk.fire(&[0]).unwrap();
        }
        s_ref.finish().unwrap();
        s_chk.advance_forced(n, |j| s_ref.bit(j)).unwrap();
        assert_eq!(s_ref.revealed(), s_chk.revealed());
        assert_eq!(s_ref.coins(), s_chk.coins());
        s_chk.check_against_law().unwrap();
    }
    // Plain determined bit rejection (no faults -> all bits must be 0).
    s_chk.restart(&[], 1);
    assert!(s_chk.advance_forced(1, |_| true).is_err());
    // Out-of-bounds rejection.
    s_chk.restart(&[], 1);
    assert!(s_chk.advance_forced(n + 1, |_| false).is_err());
    // Dependent-on-coins bit rejection: fire line 0 (X on q3 -> Option-A CZ on q4, q5 -> det 4 and det 5
    // are coin-coupled; after forcing det 3..5, forcing the wrong dependent bit must error!).
    let mut found_dep_err = false;
    for l in 0..cm.num_lines() as u32 {
        let law = cm.law_sparse(&[l], &mut sc).unwrap();
        if law.rank() > 0 {
            // Find a non-pivot column `bad_j` in `0..n` whose value is determined once all earlier columns are 0.
            let pivs: Vec<u32> = law.coins.iter().map(|c| c[0]).collect();
            for bad_j in 0..n {
                if pivs.binary_search(&(bad_j as u32)).is_err() {
                    let expected = law.offset.binary_search(&(bad_j as u32)).is_ok();
                    s_chk.restart(&[l], 1);
                    let res = s_chk.advance_forced(bad_j + 1, |j| {
                        if j == bad_j {
                            !expected
                        } else if pivs.binary_search(&(j as u32)).is_ok() {
                            false
                        } else {
                            law.offset.binary_search(&(j as u32)).is_ok()
                        }
                    });
                    assert!(res.is_err(), "advance_forced accepted impossible bit {bad_j} for line {l}");
                    found_dep_err = true;
                    break;
                }
            }
            if found_dep_err {
                break;
            }
        }
    }
    assert!(found_dep_err);
}

#[test]
fn ccz_short_legs_and_gate_eta_match_compose_short() {
    use xtim_rs::{CausalModelV3, SparseComposed};

    let stim_pure = "
        H 0 1 2 3 4 5
        X_ERROR(0.05) 3
        CCZ 3 4 5
        Z_ERROR(0.02) 4
        CCZ 3 4 5
        X_ERROR(0.04) 0 1
        CCZ 0 1 2
        X_ERROR(0.03) 2
        X_ERROR(0.25) 0 1 2
        CCZ 0 1 2
        H 0 1 2 3 4 5
        M 0 1 2 3 4 5
        DETECTOR rec[-6]
        DETECTOR rec[-5]
        DETECTOR rec[-4]
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    ";
    let cm = CausalModelV3::compile(stim_pure).unwrap();
    let q = cm.query();
    let ng = q.short_gates().expect("pure-CCZ circuit should support direct short_gates");
    assert_eq!(ng, 4);

    // Mixed CCZ + T circuit does not admit a plain sum over CCZ gates -> short_gates() is None.
    let stim_mixed = "
        H 0 1 2
        X_ERROR(0.05) 0 1 2
        CCZ 0 1 2
        T 0
        X_ERROR(0.03) 0
        T_DAG 0
        CCZ 0 1 2
        H 0 1 2
        M 0 1 2
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    ";
    let cm_mix = CausalModelV3::compile(stim_mixed).unwrap();
    assert_eq!(cm_mix.query().short_gates(), None);

    // Compare sum of short_gate_eta over short_legs_into against compose_short_into on random
    // line sets, and check XOR linearity of short_legs_into over unions of line sets.
    let mut sc = cm.query_scratch();
    let mut comp = SparseComposed::default();
    let mut legs = Vec::new();
    let mut legs_a = Vec::new();
    let mut legs_b = Vec::new();
    let nl = cm.num_lines() as u32;
    let mut pos = xtim_rs::rng::block_pos(2026, 1, 0);

    for trial in 0..200 {
        let k = (xtim_rs::rng::next_word(&mut pos) as usize) % (nl as usize + 1);
        let mut lines: Vec<u32> = (0..k)
            .map(|_| (xtim_rs::rng::next_word(&mut pos) as u32) % nl)
            .collect();
        if trial % 4 == 0 && !lines.is_empty() {
            // Exercise duplicate cancellation.
            let dup = lines[0];
            lines.push(dup);
        }

        q.compose_short_into(&lines, &mut sc, &mut comp).unwrap();
        q.short_legs_into(&lines, &mut sc, &mut legs);

        let mut acc = vec![0u8; cm.num_axes()];
        for &(g, h) in &legs {
            assert!((g as usize) < ng && h > 0 && h < 8);
            q.short_gate_eta(g, h, &mut |a, e| {
                acc[a as usize] = (acc[a as usize] + e) & 3;
            });
        }
        let sum_eta: Vec<(u32, u8)> = acc
            .iter()
            .enumerate()
            .filter(|&(_, &e)| e != 0)
            .map(|(a, &e)| (a as u32, e))
            .collect();
        assert_eq!(sum_eta, comp.eta, "trial {trial}: sum of short_gate_eta != compose_short_into");

        // XOR linearity: legs(A ++ B) == legs(A) XOR legs(B) per gate.
        let mid = lines.len() / 2;
        q.short_legs_into(&lines[..mid], &mut sc, &mut legs_a);
        q.short_legs_into(&lines[mid..], &mut sc, &mut legs_b);
        let mut xor_pat = vec![0u8; ng];
        for &(g, h) in legs_a.iter().chain(&legs_b) {
            xor_pat[g as usize] ^= h;
        }
        let mut got_pat = vec![0u8; ng];
        for &(g, h) in &legs {
            got_pat[g as usize] ^= h;
        }
        assert_eq!(got_pat, xor_pat, "trial {trial}: short_legs_into failed XOR linearity");
    }
}

#[test]
fn causal_advance_tape_reproducible_and_matches_advance() {
    use xtim_rs::CausalModelV3;

    let stim = "
        H 0 1 2 3 4 5
        X_ERROR(0.08) 0 1 2
        CCZ 0 1 2
        Z_ERROR(0.05) 0 1 2
        X_ERROR(0.25) 0 1 2
        CCZ 0 1 2
        X_ERROR(0.08) 3 4 5
        CCZ 3 4 5
        Z_ERROR(0.05) 3 4 5
        CCZ 3 4 5
        H 0 1 2 3 4 5
        M 0 1 2 3 4 5
        DETECTOR rec[-6]
        DETECTOR rec[-5]
        DETECTOR rec[-4]
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    ";
    let cm = CausalModelV3::compile(stim).unwrap();
    let q = cm.query();
    let mut sc = cm.query_scratch();
    let d = cm.num_detectors();
    let n = d + cm.num_observables();

    let mut pos = xtim_rs::rng::block_pos(777, 1, 0);
    let mut nz = Vec::new();
    let mut s_adv = cm.shot(&[], 1);
    let mut s_t1 = cm.shot(&[], 1);
    let mut s_t2 = cm.shot(&[], 1);

    for sh in 0..40u64 {
        cm.sample_noise(&mut pos, &mut nz);

        // 1. Two independent shots with the same fixed tape produce identical outcomes & coins.
        let fixed_tape = [0xA5A5_5A5A_u64 ^ sh.wrapping_mul(0x9E37_79B9)];
        s_t1.restart(&nz, 10 + sh);
        s_t2.restart(&nz, 9999 + sh);
        s_t1.advance_tape(3, &fixed_tape).unwrap();
        s_t2.advance_tape(3, &fixed_tape).unwrap();
        s_t1.advance_tape(n, &fixed_tape).unwrap();
        s_t2.advance_tape(n, &fixed_tape).unwrap();
        assert_eq!(s_t1.revealed(), s_t2.revealed());
        assert_eq!(s_t1.coins(), s_t2.coins());
        s_t1.check_against_law().unwrap();

        // 2. Construct the exact coin tape (y ^ base_bit) of an `advance` run and verify
        //    `advance_tape` reproduces `advance` bit-for-bit with a different RNG seed.
        s_adv.restart(&nz, 500 + sh);
        s_adv.advance(n).unwrap();

        let comp = q.compose_sparse(&nz, &mut sc).unwrap();
        let mut base = 0u64;
        for &c in &comp.flips {
            base ^= 1u64 << c;
        }
        for &(a, e) in &comp.eta {
            if e == 2 {
                for &c in q.axis_image(a as usize) {
                    base ^= 1u64 << c;
                }
            }
        }
        let tape = [s_adv.revealed()[0] ^ base];
        s_t1.restart(&nz, 123456 + sh);
        s_t1.advance_tape(3, &tape).unwrap();
        s_t1.advance_tape(n, &tape).unwrap();
        assert_eq!(s_t1.revealed(), s_adv.revealed(), "shot {sh}: advance_tape != advance");
        assert_eq!(s_t1.coins(), s_adv.coins(), "shot {sh}: coin count mismatch");
    }

    // Error paths: empty/short tape, out-of-range upto, and after spent.
    s_t1.restart(&[], 1);
    assert!(s_t1.advance_tape(1, &[]).is_err());
    assert!(s_t1.advance_tape(n + 1, &[0]).is_err());
    s_t1.advance_tape(d, &[0]).unwrap();
    let _ = s_t1.observables_zero_probability().unwrap();
    assert!(s_t1.advance_tape(n, &[0]).is_err());
}

#[test]
fn causal_observables_target_probabilities_exact_vs_brute_force() {
    use xtim_rs::CausalModelV3;

    // Tiny circuit with 2 detectors, 2 observables (4 target vectors), and a non-Clifford CCZ
    // coupling detectors and observables so conditional probabilities take values in {0, 1/4, 1/2, 1}.
    let stim = "
        H 0 1 2 3
        X_ERROR(0.07) 0 1 2
        CCZ 0 1 2
        CX 2 3
        Z_ERROR(0.05) 0 3
        CCZ 0 1 2
        H 0 1 2 3
        M 0 1 2 3
        DETECTOR rec[-4]
        DETECTOR rec[-3]
        OBSERVABLE_INCLUDE(0) rec[-2]
        OBSERVABLE_INCLUDE(1) rec[-1]
    ";
    let cm = CausalModelV3::compile(stim).unwrap();
    let d = cm.num_detectors();
    let o = cm.num_observables();
    let n = d + o;
    let nl = cm.num_lines();
    assert_eq!(d, 2);
    assert_eq!(o, 2);
    assert!(nl <= 10, "expected tiny circuit for exhaustive 2^L enumeration, got {nl} lines");

    let targets: Vec<Vec<bool>> = (0..(1usize << o))
        .map(|m| (0..o).map(|k| ((m >> k) & 1) != 0).collect())
        .collect();

    // Brute-force joint distribution P(D = det_mask, O = obs_mask) over all 2^nl fault patterns
    // AND exact per-(fault_subset, det_mask) conditional probability check.
    let mut bf_joint = [[0.0f64; 4]; 4];
    let mut causal_joint = [[0.0f64; 4]; 4];
    let mut shot = cm.shot(&[], 1);

    for fmask in 0..(1usize << nl) {
        let mut p_fault = 1.0f64;
        let mut lines = Vec::new();
        for l in 0..nl {
            let p = cm.f.line_p[l];
            if (fmask >> l) & 1 != 0 {
                p_fault *= p;
                lines.push(l as u32);
            } else {
                p_fault *= 1.0 - p;
            }
        }
        let law = cm.f.law_ref(&lines).unwrap();
        let rank = law.coins.len();
        let n_out = 1usize << rank;
        let mut counts = [[0u32; 4]; 4];
        for cmask in 0..n_out {
            let mut w = law.offset.w[0];
            for (r, coin) in law.coins.iter().enumerate() {
                if (cmask >> r) & 1 != 0 {
                    w ^= coin.w[0];
                }
            }
            let dm = (w & ((1u64 << d) - 1)) as usize;
            let om = ((w >> d) & ((1u64 << o) - 1)) as usize;
            counts[dm][om] += 1;
            bf_joint[dm][om] += p_fault / (n_out as f64);
        }

        for dm in 0..(1usize << d) {
            let det_cnt: u32 = counts[dm].iter().sum();
            if det_cnt == 0 {
                continue;
            }
            shot.restart(&lines, 1);
            shot.advance_forced(d, |j| ((dm >> j) & 1) != 0).unwrap();
            let p_det = 0.5f64.powi(shot.coins() as i32);
            assert!(
                (p_det - (det_cnt as f64 / n_out as f64)).abs() < 1e-15,
                "fmask={fmask:#b} dm={dm}: detector prob mismatch"
            );

            // Call twice to verify it does not mutate or end the shot.
            let probs = shot.observables_target_probabilities(&targets).unwrap();
            let probs2 = shot.observables_target_probabilities(&targets).unwrap();
            assert_eq!(probs, probs2);
            assert_eq!(probs.len(), targets.len());

            for om in 0..(1usize << o) {
                let expected = counts[dm][om] as f64 / det_cnt as f64;
                assert!(
                    (probs[om] - expected).abs() < 1e-15,
                    "fmask={fmask:#b} dm={dm} om={om}: got {} expected {expected}",
                    probs[om]
                );
                causal_joint[dm][om] += p_fault * p_det * probs[om];
            }
            // Must agree with observables_zero_probability (which then ends the shot).
            let p0 = shot.observables_zero_probability().unwrap();
            assert!((p0 - probs[0]).abs() < 1e-15);
            assert!(shot.observables_target_probabilities(&targets).is_err());
        }
    }

    let mut total = 0.0f64;
    for dm in 0..4 {
        for om in 0..4 {
            assert!(
                (bf_joint[dm][om] - causal_joint[dm][om]).abs() < 1e-14,
                "joint mismatch at (d={dm}, o={om}): bf={} causal={}",
                bf_joint[dm][om],
                causal_joint[dm][om]
            );
            total += causal_joint[dm][om];
        }
    }
    assert!((total - 1.0).abs() < 1e-14, "total probability must be 1, got {total}");

    // Error checks: before all detectors revealed, wrong target length, after finish.
    shot.restart(&[], 1);
    assert!(shot.observables_target_probabilities(&targets).is_err());
    shot.advance(d).unwrap();
    assert!(shot.observables_target_probabilities(&[vec![false]]).is_err());
    shot.advance(n).unwrap();
    assert!(shot.observables_target_probabilities(&targets).is_err());
}

#[test]
fn sampler_v3_postselect_exact_and_thread_invariant_across_backends() {
    // Non-Clifford CCZ + T circuit with multiple detectors, observables, and non-trivial acceptance.
    let stim = "\
        H 0 1 2 3\n\
        DEPOLARIZE1(0.03) 0 1 2 3\n\
        CCZ 0 1 2\n\
        T 3\n\
        CX 0 3\n\
        DEPOLARIZE2(0.04) 0 3\n\
        DEPOLARIZE2(0.03) 1 2\n\
        CX 0 3\n\
        T_DAG 3\n\
        CCZ 0 1 2\n\
        H 0 1 2 3\n\
        M 0 1 2 3\n\
        DETECTOR rec[-4]\n\
        DETECTOR rec[-3]\n\
        OBSERVABLE_INCLUDE(0) rec[-2]\n\
        OBSERVABLE_INCLUDE(1) rec[-1]\n";
    let compiled = xtim_rs::compile_stim_to_xdem3(stim, xtim_rs::CompileV3Options::default()).unwrap();
    let f = &compiled.model;
    assert_eq!(f.d, 2);
    assert_eq!(f.o, 2);

    // Reference distribution from full un-postselected sampling on Flat backend.
    let n_ref = 120_000usize;
    let mut ref_sampler = xtim_rs::SamplerV3::new(f, xtim_rs::Backend::Flat).unwrap();
    let ref_out = ref_sampler.sample(n_ref, 42, 2).unwrap();

    for mask in [vec![1u8, 1u8], vec![1u8, 0u8], vec![0u8, 0u8]] {
        let mut ref_pass = 0u64;
        let mut ref_obs1 = [0u64; 2];
        for s in 0..n_ref {
            let db = ref_out.dets[s];
            let ok = (0..f.d).all(|j| mask[j] == 0 || ((db >> j) & 1) == 0);
            if ok {
                ref_pass += 1;
                let ob = ref_out.obs[s];
                ref_obs1[0] += u64::from(ob & 1);
                ref_obs1[1] += u64::from((ob >> 1) & 1);
            }
        }
        let ref_acc = ref_pass as f64 / n_ref as f64;
        let ref_o0 = ref_obs1[0] as f64 / ref_pass.max(1) as f64;

        for backend in [
            xtim_rs::Backend::Flat,
            xtim_rs::Backend::Bitsliced,
            xtim_rs::Backend::Sparse,
        ] {
            let mut s1 = xtim_rs::SamplerV3::new(f, backend).unwrap();
            let mut s4 = xtim_rs::SamplerV3::new(f, backend).unwrap();
            // Wrong mask length must error.
            assert!(s1.sample_ps(100, 7, 1, &[1]).is_err());

            let out1 = s1.sample_ps(n_ref, 777, 1, &mask).unwrap();
            let out4 = s4.sample_ps(n_ref, 777, 4, &mask).unwrap();
            assert_eq!(out1.attempts, n_ref as u64);
            assert_eq!(out1.passed, out4.passed, "{backend:?} mask={mask:?}: 1T != 4T passed");
            assert_eq!(out1.early, out4.early, "{backend:?} mask={mask:?}: 1T != 4T early");
            assert_eq!(out1.dets, out4.dets, "{backend:?} mask={mask:?}: 1T != 4T dets");
            assert_eq!(out1.obs, out4.obs, "{backend:?} mask={mask:?}: 1T != 4T obs");
            assert_eq!(out1.dets.len(), out1.passed as usize * out1.det_bytes);
            assert_eq!(out1.obs.len(), out1.passed as usize * out1.obs_bytes);

            // Every returned survivor must satisfy the post-selection mask.
            for i in 0..out1.passed as usize {
                let db = out1.dets[i];
                for j in 0..f.d {
                    if mask[j] != 0 {
                        assert_eq!((db >> j) & 1, 0, "{backend:?}: survivor violated mask[{j}]");
                    }
                }
            }
            let acc = out1.passed as f64 / n_ref as f64;
            let sigma_acc = ((ref_acc * (1.0 - ref_acc)) / n_ref as f64).sqrt().max(1e-4);
            assert!(
                (acc - ref_acc).abs() < 6.0 * sigma_acc,
                "{backend:?} mask={mask:?}: acc={acc:.5} vs ref={ref_acc:.5}"
            );
            let obs0_ones: u64 = out1.obs.iter().map(|&b| u64::from(b & 1)).sum();
            let o0 = obs0_ones as f64 / out1.passed.max(1) as f64;
            let sigma_o0 = ((ref_o0 * (1.0 - ref_o0)) / out1.passed.max(1) as f64).sqrt().max(1e-4);
            assert!(
                (o0 - ref_o0).abs() < 6.0 * sigma_o0,
                "{backend:?} mask={mask:?}: o0={o0:.5} vs ref={ref_o0:.5}"
            );
        }
    }
}
