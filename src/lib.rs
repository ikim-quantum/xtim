//! Lean, high-performance Rust `stim -> xdem` compiler and `xdem` sampler (zero bare state).

pub mod bits;
pub mod branches;
pub mod causal;
pub mod compiler;
pub mod dem;
pub mod error;
#[doc(hidden)]
pub mod framed;
pub mod mwpm;
pub mod open_port;
pub mod output_state;
pub mod pauli;
pub mod rng;
pub mod rotation_form;
pub mod sampler;
pub mod scoring;
pub mod stim;
pub mod tableau;
pub mod xdem;
pub mod xdem3;

pub use bits::Bits;
pub use branches::{
    bits_total_width, detector_branch_spans, emit_resolved_text, emit_resolved_text_from_parsed,
    if_driving_bits, if_driving_global_offsets, resolve_branches, resolve_branches_text,
};
pub use causal::{CausalModel, CausalShot, FaultLine, FaultSite, Handle, HANDLE_P};
pub use compiler::{
    compile_stim_to_xdem, compile_stim_to_xdem_file, compile_stim_to_xdem_text, CompileOptions,
    CompileResult, CompileTextResult,
};
pub use dem::{
    canonical_report, canonical_report_from_parsed, decompose_one, dem_column_layout,
    dem_edge_model, detector_determinism, detector_determinism_from_parsed, erasure_candidates,
    expectation_frames, export_dem, sig_xor, DecomposedMech, DemColumnLayout, DemEdgeModel,
    DemExportResult, DemFormat, DemOptions, DeterminismResult, FrameCheckResult,
    DEM_CLIFFORD_CUTOFF_DEFAULT, DEM_SUPPORT_CAP,
};
pub use error::{Result, XtimError};
pub use framed::{FramedSuperposition, RefReadResult};
pub use output_state::{
    analyze_output, analyze_output_from_parsed, analyze_output_from_text, hermitian_sign,
    magic_shift_kernel, output_candidates, qubit_ends, stabilize_magic_columns, OutputAnalysis,
    OutputVerdict, QubitEnd,
};
pub use pauli::{Pauli, PauliBasis};
pub use rotation_form::{
    build_parity_form, build_pauli_rotation_form, complete_lagrangian_z,
    diagonalize_commuting_layer, even_residue_symbolic, fast_todd_reduce_u32,
    fast_todd_reduce_wide, settle_even_entries, DiagResult, EvenMonomial, EvenResidue, ParityForm,
    PauliRotationForm, Projector, ResidueColumn, RotationEntry, ZTerm, C64,
};
pub use sampler::{
    score_plain, FiredLines, PsCounts, PsSampleOutput, SampleOutput, SamplerCounters, XdemSampler,
    XdemSpanTest, DEFAULT_CACHE_CAP,
};
pub use scoring::{Correction, CorrectionOut, KObs, LinesAction};
pub use stim::{
    defer_measurements, defer_measurements_with_map, parse_stim_circuit, Circuit, GateKind,
    IfGuard, NoiseChannel, ParseInfo, ParsedStim,
};
pub use tableau::{
    dagger_cliff_list, disentangle_generators_sparse, AffineSupport, CliffGate, CliffordTableau,
    SparsePauli,
};
pub use xdem::{
    compose, emit, invisible_residues, late_axes, law, law_into, law_summary, parse, r2b_available,
    Axis, AxisView, Composed, Law, LawScratch, LawSummary, Rot, XdemFile,
};
pub use xdem3::{
    compile_stim_to_xdem3, Backend, CausalModelV3, CausalShotV3, CompileV3Options, CompiledV3,
    FactoredXdem, GateRec, QueryRef, QueryScratch, QueryV3, SampleStats, SampleV3Out,
    SampleV3PsOut, SamplerV3, ScoreOut, ScorerV3, SparseComposed, SparseLaw, TracedFaultV3,
};
