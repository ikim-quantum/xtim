//! Open logical ports for `xdem` (`xdem 2`): compile a gadget with `k` open logical inputs and a
//! promised ideal logical unitary `V`, then execute exact conditional instruments across seams on a
//! live `2^k` logical state. `xdem 1` is untouched.
//!
//! - [`algebra`]: complex scalars, stack-inline arbitrary-width [`BitMask`], phase-exact logical
//!   Paulis, ideal logical circuits, and exact `Z_4` Gauss sums.
//! - [`format`]: the `xdem 2` text format (parse / canonical emit / validation, contract
//!   certification).
//! - [`compile`]: direct open-port compiler (Choi-augmented compile, input mechanisms, logical
//!   subspace compression, optional fault provenance).
//! - [`instrument`]: flat stride-packed model, structural instrument cache, allocation-free scratch.
//! - [`runner`]: sequential composition (`LogicalState`, `OpenPortGadget`, `Runner`).
//! - [`window`]: matrix-free single-fault decoder tables and stitched-window DEMs across seams.
//! - [`decoder`]: minimal sliding-window Sparse Blossom MWPM bridge over stitched windows.
//! - [`verify`]: dense-matrix and conditional Choi verification helpers (outside the hot core).

pub mod algebra;
pub mod compile;
pub mod decoder;
pub mod factored;
pub mod format;
pub mod instrument;
pub mod runner;
pub mod verify;
pub mod window;

pub use algebra::{gauss_z4, BitMask, Cx, LGate, LPauli, LogicalCircuit};
pub use compile::{
    compile_open_port, compile_open_port_traced, BodyFault, CodeBlock, FaultMap, FaultSite,
    OpenPortSpec, PauliStr,
};
pub use decoder::{
    xor_reduce_usize, SubgraphSpec, WindowMwpmBuilder, WindowMwpmGraph, WindowMwpmScratch,
    WindowMwpmSet, DEFAULT_WEIGHT_SCALE,
};
pub use factored::{
    compile_open_port_v3, compile_open_port_v3_traced, FactoredPort, FactoredPortGadget,
    FactoredPortModel,
};
pub use format::{emit_v2, parse_v2, Contract, Direction, PortMeta, XdemFile2};
pub use instrument::{
    Composite, InstrumentCache, InstrumentCore, OpenPortModel, OutcomeKey, ShotInstrument, ShotRng,
    ShotScratch,
};
pub use runner::{
    Basis, Correction, FrameRegister, GadgetOutcome, LineSampler, LogicalState, OpenPortGadget,
    Runner,
};
pub use window::{
    FaultBranch, SeamSpec, WindowDem, WindowEdge, WindowEdgeRef, WindowStep, WindowTransform,
};
