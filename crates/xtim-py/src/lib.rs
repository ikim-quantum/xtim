//! Thin PyO3 bindings for `xtim` v5.0 (pure Rust `xdem 3` core).

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::create_exception;
use pyo3::exceptions::{
    PyException, PyIndexError, PyMemoryError, PyOverflowError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyList, PyString, PyTuple, PyType};

use xtim_rs::mwpm::{PathMode, SparseMwpmGraph, SparseMwpmScratch};
use xtim_rs::xdem3::{bin as v3bin, lower as v3lower, text as v3text, validate as v3val};
use xtim_rs::{
    analyze_output_from_parsed, canonical_report_from_parsed, compile_stim_to_xdem3,
    compile_stim_to_xdem_text, detector_determinism_from_parsed, export_dem, hermitian_sign,
    output_candidates, parse_stim_circuit, resolve_branches_text, xdem, Backend, CausalModelV3,
    CausalShotV3, CompileOptions, CompileV3Options, Correction, DemFormat, DemOptions,
    FactoredXdem, GateRec, OutputVerdict, QueryScratch, SamplerV3, ScorerV3, SparseComposed,
    SparseLaw, XdemSampler, XtimError as CoreError, DEFAULT_CACHE_CAP,
};

create_exception!(xtim, XtimError, PyException, "Base exception for xtim errors.");
create_exception!(
    xtim,
    XtimParseError,
    XtimError,
    "Raised when a Stim circuit fails to parse."
);
create_exception!(
    xtim,
    XtimXdemError,
    XtimError,
    "Raised when an xdem 1/3 text or binary payload fails to parse or validate."
);
create_exception!(
    xtim,
    XtimDemError,
    XtimError,
    "Raised when circuit-to-xdem/DEM compilation fails."
);

fn map_err(e: CoreError) -> PyErr {
    match e {
        CoreError::StimParse(s) => XtimParseError::new_err(s),
        CoreError::XdemFile(s) => XtimXdemError::new_err(s),
        CoreError::Compile { message, .. } => XtimDemError::new_err(message),
        CoreError::InvalidArg(s) => PyValueError::new_err(s),
        CoreError::Capacity(s) => PyMemoryError::new_err(s),
        CoreError::Internal(s) => XtimError::new_err(s),
    }
}

fn check_approx_disjoint(v: f64) -> PyResult<f64> {
    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
        return Err(PyValueError::new_err(format!(
            "approximate_disjoint_errors must be a finite float in [0, 1] (or bool), got {v}"
        )));
    }
    Ok(v)
}

fn parse_backend(s: &str) -> PyResult<Backend> {
    Backend::parse(s).ok_or_else(|| {
        PyValueError::new_err(format!(
            "unknown backend {s:?}; expected 'auto', 'flat', 'bitsliced', or 'sparse'"
        ))
    })
}

fn parse_correction(s: &str) -> PyResult<Correction> {
    match s {
        "r2b" => Ok(Correction::R2b),
        "optimal" => Ok(Correction::Optimal),
        "none" => Ok(Correction::None),
        other => Err(PyValueError::new_err(format!(
            "unknown correction {other:?}; expected 'r2b', 'optimal', or 'none'"
        ))),
    }
}

fn parse_path_mode(s: &str) -> PyResult<PathMode> {
    match s {
        "guided" => Ok(PathMode::Guided),
        "unguided" => Ok(PathMode::Unguided),
        other => Err(PyValueError::new_err(format!(
            "unknown path mode {other:?}; expected 'guided' or 'unguided'"
        ))),
    }
}

fn check_sample_size(shots: usize, db: usize, ob: usize) -> PyResult<()> {
    let max_b = db.max(ob);
    match shots.checked_mul(max_b) {
        Some(n) if n <= isize::MAX as usize => Ok(()),
        _ => Err(PyOverflowError::new_err(format!(
            "sample buffer size overflows ({shots} shots x {max_b} bytes)"
        ))),
    }
}

fn vec_to_pyarray2<'py>(
    py: Python<'py>,
    data: Vec<u8>,
    rows: usize,
    cols: usize,
) -> PyResult<Py<PyArray2<u8>>> {
    let arr1 = PyArray1::from_vec(py, data);
    let arr2 = arr1.reshape([rows, cols])?;
    Ok(arr2.unbind())
}

fn is_xdem3_text(s: &str) -> bool {
    for line in s.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let mut it = t.split_ascii_whitespace();
        return it.next() == Some("xdem") && it.next() == Some("3");
    }
    false
}

fn extract_ps_flags(obj: &Bound<'_, PyAny>, d: usize) -> PyResult<Vec<u8>> {
    if let Ok(s) = obj.cast::<PyString>() {
        let text = s.to_str()?;
        if text == "all" {
            return Ok(vec![1u8; d]);
        }
        return Err(PyValueError::new_err(format!(
            "postselect string must be 'all', got {text:?}"
        )));
    }
    if obj.is_instance_of::<PyBytes>() || obj.is_instance_of::<PyByteArray>() {
        return Err(PyTypeError::new_err(
            "postselect must be 'all' or a 1D boolean/0-1 sequence of length num_detectors, not bytes",
        ));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, bool>>() {
        let sl = arr.as_array();
        if sl.len() != d {
            return Err(PyValueError::new_err(format!(
                "postselect mask length {} != num_detectors ({d})",
                sl.len()
            )));
        }
        return Ok(sl.iter().map(|&b| u8::from(b)).collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u8>>() {
        let sl = arr.as_array();
        if sl.len() != d {
            return Err(PyValueError::new_err(format!(
                "postselect mask length {} != num_detectors ({d})",
                sl.len()
            )));
        }
        return Ok(sl.iter().map(|&x| u8::from(x != 0)).collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        let sl = arr.as_array();
        if sl.len() != d {
            return Err(PyValueError::new_err(format!(
                "postselect mask length {} != num_detectors ({d})",
                sl.len()
            )));
        }
        return Ok(sl.iter().map(|&x| u8::from(x != 0)).collect());
    }
    if let Ok(v) = obj.extract::<Vec<bool>>() {
        if v.len() != d {
            return Err(PyValueError::new_err(format!(
                "postselect mask length {} != num_detectors ({d})",
                v.len()
            )));
        }
        return Ok(v.into_iter().map(u8::from).collect());
    }
    let v: Vec<u8> = obj.extract().map_err(|_| {
        PyTypeError::new_err(
            "postselect must be 'all' or a 1D boolean/0-1 sequence of length num_detectors",
        )
    })?;
    if v.len() != d {
        return Err(PyValueError::new_err(format!(
            "postselect mask length {} != num_detectors ({d})",
            v.len()
        )));
    }
    Ok(v.into_iter().map(|x| u8::from(x != 0)).collect())
}

fn extract_det_words(obj: &Bound<'_, PyAny>, d: usize) -> PyResult<Vec<u64>> {
    if obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
        || obj.is_instance_of::<PyByteArray>()
    {
        return Err(PyTypeError::new_err(
            "dets must be an unpacked 1D boolean/0-1 sequence of length num_detectors",
        ));
    }
    let bits: Vec<u8> = if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, bool>>() {
        arr.as_array().iter().map(|&b| u8::from(b)).collect()
    } else if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u8>>() {
        arr.as_array().iter().copied().collect()
    } else if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        arr.as_array().iter().map(|&x| u8::from(x != 0)).collect()
    } else if let Ok(v) = obj.extract::<Vec<bool>>() {
        v.into_iter().map(u8::from).collect()
    } else {
        obj.extract::<Vec<u8>>().map_err(|_| {
            PyTypeError::new_err(
                "dets must be an unpacked 1D boolean/0-1 sequence of length num_detectors",
            )
        })?
    };
    if bits.len() != d {
        return Err(PyValueError::new_err(format!(
            "dets length {} != num_detectors ({d}); pass an unpacked 1D boolean/0-1 sequence \
             of length {d} (e.g. np.unpackbits(row, bitorder='little')[:{d}])",
            bits.len()
        )));
    }
    let mut words = vec![0u64; d.div_ceil(64)];
    for (i, &b) in bits.iter().enumerate() {
        if b != 0 {
            words[i >> 6] |= 1u64 << (i & 63);
        }
    }
    Ok(words)
}

fn extract_targets(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<bool>>> {
    if obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
        || obj.is_instance_of::<PyByteArray>()
    {
        return Err(PyTypeError::new_err(
            "targets must be a sequence of sequences of bool or 0/1",
        ));
    }
    if let Ok(v) = obj.extract::<Vec<Vec<bool>>>() {
        return Ok(v);
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err("targets must be a sequence of sequences of bool or 0/1")
    })?;
    let mut out = Vec::new();
    for row in iter {
        let row = row?;
        if row.is_instance_of::<PyString>()
            || row.is_instance_of::<PyBytes>()
            || row.is_instance_of::<PyByteArray>()
        {
            return Err(PyTypeError::new_err(
                "each target must be a sequence of bool or 0/1",
            ));
        }
        if let Ok(v) = row.extract::<Vec<bool>>() {
            out.push(v);
            continue;
        }
        let row_iter = row
            .try_iter()
            .map_err(|_| PyTypeError::new_err("each target must be a sequence of bool or 0/1"))?;
        let mut bits = Vec::new();
        for item in row_iter {
            let item = item?;
            if let Ok(b) = item.extract::<bool>() {
                bits.push(b);
            } else if let Ok(v) = item.extract::<i64>() {
                match v {
                    0 => bits.push(false),
                    1 => bits.push(true),
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "target bit must be bool or 0/1, got {v}"
                        )));
                    }
                }
            } else {
                return Err(PyTypeError::new_err(
                    "target entries must be bool or 0/1 integers",
                ));
            }
        }
        out.push(bits);
    }
    Ok(out)
}

fn check_line_ids(lines: &[u32], nl: usize, who: &str) -> PyResult<()> {
    for &l in lines {
        if (l as usize) >= nl {
            return Err(PyValueError::new_err(format!(
                "{who}: line id {l} out of range (num_lines = {nl})"
            )));
        }
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// FactoredXdem (xdem 3 model)
// -----------------------------------------------------------------------------

/// Factored extended detector error model (`xdem 3`).
///
/// Construct via `Circuit.compile_xdem()`, `compile_xdem3()`, `FactoredXdem.from_text()`,
/// `FactoredXdem.from_bytes()`, or `FactoredXdem.load()`.
#[pyclass(name = "FactoredXdem", module = "xtim")]
struct PyFactoredXdem {
    model: Arc<FactoredXdem>,
    gates: Arc<Vec<GateRec>>,
    pure_ccz: bool,
    causal_cache: OnceLock<Arc<CausalModelV3>>,
}

impl PyFactoredXdem {
    fn from_parts(model: FactoredXdem, gates: Vec<GateRec>, pure_ccz: bool) -> Self {
        Self {
            model: Arc::new(model),
            gates: Arc::new(gates),
            pure_ccz,
            causal_cache: OnceLock::new(),
        }
    }

    fn get_or_build_causal(&self) -> Arc<CausalModelV3> {
        Arc::clone(self.causal_cache.get_or_init(|| {
            Arc::new(CausalModelV3::with_gates_pure(
                (*self.model).clone(),
                (*self.gates).clone(),
                self.pure_ccz,
            ))
        }))
    }
}

#[pymethods]
impl PyFactoredXdem {
    /// Parse and validate a canonical `xdem 3` text string.
    #[classmethod]
    fn from_text(_cls: &Bound<'_, PyType>, py: Python<'_>, text: &str) -> PyResult<Self> {
        let f = py
            .detach(|| {
                let f = v3text::parse_str(text)?;
                v3val::validate_load(&f)?;
                Ok::<FactoredXdem, CoreError>(f)
            })
            .map_err(map_err)?;
        Ok(Self::from_parts(f, Vec::new(), false))
    }

    /// Decode a binary `.xdem3b` cache (or UTF-8 `.xdem3` text) from `bytes`.
    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, py: Python<'_>, data: &[u8]) -> PyResult<Self> {
        let f = py
            .detach(|| {
                let (f, meta) = v3bin::load_any(data)?;
                if meta.is_none() {
                    v3val::validate_load(&f)?;
                }
                Ok::<FactoredXdem, CoreError>(f)
            })
            .map_err(map_err)?;
        Ok(Self::from_parts(f, Vec::new(), false))
    }

    /// Load an `.xdem3` text or `.xdem3b` binary file from `path`.
    #[classmethod]
    fn load(_cls: &Bound<'_, PyType>, py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let f = py.detach(|| -> PyResult<FactoredXdem> {
            let bytes = std::fs::read(&path)
                .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
            let (f, meta) = v3bin::load_any(&bytes).map_err(map_err)?;
            if meta.is_none() {
                v3val::validate_load(&f).map_err(map_err)?;
            }
            Ok(f)
        })?;
        Ok(Self::from_parts(f, Vec::new(), false))
    }

    /// Number of detectors (`D`).
    #[getter]
    fn num_detectors(&self) -> usize {
        self.model.d
    }
    /// Number of logical observables (`O`).
    #[getter]
    fn num_observables(&self) -> usize {
        self.model.o
    }
    /// Number of gauge coordinates (`r`).
    #[getter]
    fn num_gauge(&self) -> usize {
        self.model.r
    }
    /// Number of hidden coordinates (`m`).
    #[getter]
    fn num_hidden(&self) -> usize {
        self.model.m
    }
    /// Total number of rotation axes (primitive + derived).
    #[getter]
    fn num_axes(&self) -> usize {
        self.model.num_axes()
    }
    /// Number of primitive rotation axes.
    #[getter]
    fn num_primitive_axes(&self) -> usize {
        self.model.num_primitive()
    }
    /// Number of forward XOR network nodes (`F`).
    #[getter]
    fn num_fwd(&self) -> usize {
        self.model.nf
    }
    /// Number of backward XOR network nodes (`B`).
    #[getter]
    fn num_bwd(&self) -> usize {
        self.model.nb
    }
    /// Number of controlled +/-pi/4 rotation records (`rot`).
    #[getter]
    fn num_rots(&self) -> usize {
        self.model.num_rots()
    }
    /// Total number of `error` and `input` lines.
    #[getter]
    fn num_lines(&self) -> usize {
        self.model.num_lines()
    }
    /// Number of zero-probability handle `input` lines.
    #[getter]
    fn num_inputs(&self) -> usize {
        self.model.num_inputs()
    }
    /// True if per-`CCZ` gate records from compilation are attached.
    #[getter]
    fn has_gates(&self) -> bool {
        !self.gates.is_empty()
    }

    /// Serialize to canonical `xdem 3` text.
    fn to_text(&self, py: Python<'_>) -> String {
        let m = &self.model;
        py.detach(|| v3text::emit_string(m))
    }

    /// Serialize to compact binary `.xdem3b` cache bytes.
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let m = &self.model;
        let bytes = py.detach(|| v3bin::encode(m, v3bin::CacheMeta::default()));
        PyBytes::new(py, &bytes)
    }

    /// Write the model to `path` as canonical `.xdem3` text (`binary=False`) or `.xdem3b` (`binary=True`).
    #[pyo3(signature = (path, binary=false))]
    fn save(&self, py: Python<'_>, path: PathBuf, binary: bool) -> PyResult<()> {
        let m = &self.model;
        py.detach(|| -> PyResult<()> {
            let bytes = if binary {
                v3bin::encode(m, v3bin::CacheMeta::default())
            } else {
                v3text::emit(m)
            };
            std::fs::write(&path, bytes)
                .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
            Ok(())
        })
    }

    /// Run structural (`flat=False, r2b=False`), flat-equivalence (`flat=True`), or `r2b` (`r2b=True`) checks.
    #[pyo3(signature = (flat=false, r2b=false))]
    fn validate(&self, py: Python<'_>, flat: bool, r2b: bool) -> PyResult<()> {
        let m = &self.model;
        py.detach(|| v3val::validate(m, flat, r2b)).map_err(map_err)
    }

    /// Lower to flat `xdem 1` text.
    fn lower_v1(&self, py: Python<'_>) -> PyResult<String> {
        let m = &self.model;
        let out = py
            .detach(|| {
                let mut buf = Vec::new();
                v3lower::lower_to_v1_text(m, &mut buf)?;
                Ok::<Vec<u8>, CoreError>(buf)
            })
            .map_err(map_err)?;
        String::from_utf8(out).map_err(|e| XtimError::new_err(e.to_string()))
    }

    /// Build an `XdemSampler` (`backend`: `'auto'`, `'flat'`, `'bitsliced'`, or `'sparse'`).
    #[pyo3(signature = (backend="auto", shots_hint=0))]
    fn sampler(&self, py: Python<'_>, backend: &str, shots_hint: u64) -> PyResult<PyXdemSampler> {
        let b = parse_backend(backend)?;
        let m = &self.model;
        let s = py
            .detach(|| SamplerV3::with_shots(m, b, shots_hint))
            .map_err(map_err)?;
        Ok(PyXdemSampler {
            inner: SamplerInner::V3(s),
            meta: SamplerMeta::from_v3(m),
        })
    }

    /// Return a cached `CausalModel` view for step-by-step causal simulation.
    fn causal_model(&self, py: Python<'_>) -> PyCausalModel {
        let cm = py.detach(|| self.get_or_build_causal());
        PyCausalModel { model: cm }
    }

    /// Create a reusable sparse `Query` workspace over this model.
    fn query(&self, py: Python<'_>) -> PyQuery {
        let cm = py.detach(|| self.get_or_build_causal());
        let sc = cm.query_scratch();
        PyQuery {
            model: cm,
            scratch: sc,
            comp: SparseComposed::default(),
            law: SparseLaw::default(),
        }
    }

    /// Create a reusable `Scorer` that caches per-line norms and elimination buffers across shots.
    fn scorer(&self, py: Python<'_>) -> PyScorer {
        let model = Arc::clone(&self.model);
        let scorer = py.detach(|| {
            // SAFETY: `model` is heap-allocated behind `Arc` (stable address) and stored after
            // `scorer` so `scorer` is strictly dropped before `_model`.
            let mref: &'static FactoredXdem =
                unsafe { &*(Arc::as_ptr(&model) as *const FactoredXdem) };
            ScorerV3::new(mref)
        });
        PyScorer {
            scorer,
            _model: model,
        }
    }

    /// Score one `(truth, hyp, dets)` shot (`correction`: `'r2b'`, `'optimal'`, or `'none'`).
    ///
    /// For repeated calls, prefer `model.scorer()` to reuse cached line norms and buffers.
    #[pyo3(signature = (truth, hyp, dets, correction="r2b"))]
    fn score<'py>(
        &self,
        py: Python<'py>,
        truth: Vec<u32>,
        hyp: Vec<u32>,
        dets: &Bound<'py, PyAny>,
        correction: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut sc = self.scorer(py);
        sc.score(py, truth, hyp, dets, correction)
    }

    fn __repr__(&self) -> String {
        format!(
            "FactoredXdem(D={}, O={}, r={}, m={}, axes={}, fwd={}, bwd={}, rots={}, lines={})",
            self.model.d,
            self.model.o,
            self.model.r,
            self.model.m,
            self.model.num_axes(),
            self.model.nf,
            self.model.nb,
            self.model.num_rots(),
            self.model.num_lines()
        )
    }
}

// -----------------------------------------------------------------------------
// Scorer (reusable ScorerV3 with cached line norms)
// -----------------------------------------------------------------------------

/// Reusable hypothesis scorer over a `FactoredXdem` with cached per-line norms.
#[pyclass(name = "Scorer", module = "xtim")]
struct PyScorer {
    // Drop order is declaration order: `scorer` MUST precede `_model`.
    scorer: ScorerV3<'static>,
    _model: Arc<FactoredXdem>,
}

#[pymethods]
impl PyScorer {
    /// Number of detectors (`D`).
    #[getter]
    fn num_detectors(&self) -> usize {
        self._model.d
    }
    /// Number of logical observables (`O`).
    #[getter]
    fn num_observables(&self) -> usize {
        self._model.o
    }

    /// Score hypothesis lines `hyp` against `truth` given unpacked detector bits `dets`.
    ///
    /// Returns `{"score": float, "action": str, "c": list[int]}`.
    #[pyo3(signature = (truth, hyp, dets, correction="r2b"))]
    fn score<'py>(
        &mut self,
        py: Python<'py>,
        truth: Vec<u32>,
        hyp: Vec<u32>,
        dets: &Bound<'py, PyAny>,
        correction: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let corr = parse_correction(correction)?;
        let det_words = extract_det_words(dets, self._model.d)?;
        let scorer = &mut self.scorer;
        let out = py
            .detach(|| scorer.score(&truth, &hyp, &det_words, corr))
            .map_err(map_err)?;
        let d = PyDict::new(py);
        d.set_item("score", out.score)?;
        d.set_item("action", format!("{:?}", out.action))?;
        d.set_item("c", out.c)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "Scorer(D={}, O={}, lines={})",
            self._model.d,
            self._model.o,
            self._model.num_lines()
        )
    }
}

// -----------------------------------------------------------------------------
// XdemSampler (xdem 3 + legacy xdem 1 / Stim DEM)
// -----------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct SamplerMeta {
    d: usize,
    o: usize,
    r: usize,
    m: usize,
    axes: usize,
    lines: usize,
    det_bytes: usize,
    obs_bytes: usize,
    is_v3: bool,
}

impl SamplerMeta {
    fn from_v3(f: &FactoredXdem) -> Self {
        Self {
            d: f.d,
            o: f.o,
            r: f.r,
            m: f.m,
            axes: f.num_axes(),
            lines: f.num_lines(),
            det_bytes: f.d.div_ceil(8),
            obs_bytes: f.o.div_ceil(8),
            is_v3: true,
        }
    }
    fn from_v1(s: &XdemSampler) -> Self {
        Self {
            d: s.num_detectors(),
            o: s.num_observables(),
            r: s.num_gauge(),
            m: s.num_hidden(),
            axes: s.num_axes(),
            lines: s.num_lines(),
            det_bytes: s.det_bytes(),
            obs_bytes: s.obs_bytes(),
            is_v3: false,
        }
    }
}

enum SamplerInner {
    V3(SamplerV3),
    V1(Box<XdemSampler>),
}

/// Result of post-selected sampling (`XdemSampler.sample(..., postselect=...)`).
///
/// Unpacks as `dets, obs = res` and exposes acceptance counts (`passed`, `attempts`, `early`, `acceptance_rate`).
#[pyclass(name = "PsSampleResult", module = "xtim")]
struct PyPsSampleResult {
    /// Bit-packed (`b8`) detector outcomes for passed shots, shape `(passed, det_bytes)`.
    #[pyo3(get)]
    dets: Py<PyArray2<u8>>,
    /// Bit-packed (`b8`) observable outcomes for passed shots, shape `(passed, obs_bytes)`.
    #[pyo3(get)]
    obs: Py<PyArray2<u8>>,
    /// Total attempted shots.
    #[pyo3(get)]
    attempts: u64,
    /// Number of shots that passed post-selection.
    #[pyo3(get)]
    passed: u64,
    /// Number of shots rejected early before evaluating all outcome coordinates.
    #[pyo3(get)]
    early: u64,
}

#[pymethods]
impl PyPsSampleResult {
    /// Alias for `passed`.
    #[getter]
    fn accepted(&self) -> u64 {
        self.passed
    }
    /// Alias for `attempts`.
    #[getter]
    fn shots(&self) -> u64 {
        self.attempts
    }
    /// Fraction of attempted shots that passed (`passed / attempts`, or `0.0` if `attempts == 0`).
    #[getter]
    fn acceptance_rate(&self) -> f64 {
        if self.attempts == 0 {
            0.0
        } else {
            self.passed as f64 / self.attempts as f64
        }
    }
    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let tup = PyTuple::new(
            py,
            [
                self.dets.clone_ref(py).into_any(),
                self.obs.clone_ref(py).into_any(),
            ],
        )?;
        tup.call_method0("__iter__")
    }
    fn __repr__(&self) -> String {
        format!(
            "PsSampleResult(passed={}, attempts={}, early={}, acceptance_rate={:.6})",
            self.passed,
            self.attempts,
            self.early,
            self.acceptance_rate()
        )
    }
}

/// Adaptive shot sampler over an `xdem 3` (`FactoredXdem`), legacy `xdem 1`, or Stim DEM model.
///
/// Construct from a `FactoredXdem`, `.xdem3b` `bytes`, or `.xdem3` / `.xdem` / `.dem` `str`.
#[pyclass(name = "XdemSampler", module = "xtim")]
struct PyXdemSampler {
    inner: SamplerInner,
    meta: SamplerMeta,
}

#[pymethods]
impl PyXdemSampler {
    #[new]
    #[pyo3(signature = (source, backend="auto", shots_hint=0))]
    fn new(
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        backend: &str,
        shots_hint: u64,
    ) -> PyResult<Self> {
        let b = parse_backend(backend)?;
        let v3_model: Option<Arc<FactoredXdem>> =
            if let Ok(fx) = source.extract::<PyRef<'_, PyFactoredXdem>>() {
                Some(Arc::clone(&fx.model))
            } else if let Ok(bytes) = source.cast::<PyBytes>() {
                let raw = bytes.as_bytes();
                let f = py
                    .detach(|| {
                        let (f, meta) = v3bin::load_any(raw)?;
                        if meta.is_none() {
                            v3val::validate_load(&f)?;
                        }
                        Ok::<FactoredXdem, CoreError>(f)
                    })
                    .map_err(map_err)?;
                Some(Arc::new(f))
            } else if let Ok(ba) = source.cast::<PyByteArray>() {
                let raw = ba.to_vec();
                let f = py
                    .detach(|| {
                        let (f, meta) = v3bin::load_any(&raw)?;
                        if meta.is_none() {
                            v3val::validate_load(&f)?;
                        }
                        Ok::<FactoredXdem, CoreError>(f)
                    })
                    .map_err(map_err)?;
                Some(Arc::new(f))
            } else if let Ok(text) = source.extract::<String>() {
                if is_xdem3_text(&text) {
                    let f = py
                        .detach(|| {
                            let f = v3text::parse_str(&text)?;
                            v3val::validate_load(&f)?;
                            Ok::<FactoredXdem, CoreError>(f)
                        })
                        .map_err(map_err)?;
                    Some(Arc::new(f))
                } else {
                    let s = py
                        .detach(|| {
                            let f = xdem::parse(&text)?;
                            XdemSampler::new_sampler_only(f, DEFAULT_CACHE_CAP)
                        })
                        .map_err(map_err)?;
                    let meta = SamplerMeta::from_v1(&s);
                    return Ok(Self {
                        inner: SamplerInner::V1(Box::new(s)),
                        meta,
                    });
                }
            } else if source.hasattr("__fspath__")? {
                return Err(PyTypeError::new_err(
                    "XdemSampler() takes a FactoredXdem, bytes (.xdem3b), or str (.xdem3/.xdem/.dem), \
                     not a file path; use FactoredXdem.load(path).sampler()",
                ));
            } else {
                return Err(PyTypeError::new_err(
                    "XdemSampler source must be a FactoredXdem, bytes (.xdem3b), or str (.xdem3 / .xdem / .dem)",
                ));
            };
        let m = v3_model.unwrap();
        let s = py
            .detach(|| SamplerV3::with_shots(&m, b, shots_hint))
            .map_err(map_err)?;
        Ok(Self {
            meta: SamplerMeta::from_v3(&m),
            inner: SamplerInner::V3(s),
        })
    }

    /// Selected composer backend (`'flat'`, `'bitsliced'`, `'sparse'`, or `'v1'`).
    #[getter]
    fn backend(&self) -> &'static str {
        match &self.inner {
            SamplerInner::V3(s) => s.backend_name(),
            SamplerInner::V1(_) => "v1",
        }
    }
    /// Selected outcome-law backend (`'law_kernel1'`, `'law_kernel128'`, `'sparse_elim'`, or `'legacy'`).
    #[getter]
    fn law_backend(&self) -> &'static str {
        match &self.inner {
            SamplerInner::V3(s) => s.law_name(),
            SamplerInner::V1(_) => "legacy",
        }
    }
    /// Number of detectors (`D`).
    #[getter]
    fn num_detectors(&self) -> usize {
        self.meta.d
    }
    /// Number of logical observables (`O`).
    #[getter]
    fn num_observables(&self) -> usize {
        self.meta.o
    }
    /// Number of gauge coordinates (`r`).
    #[getter]
    fn num_gauge(&self) -> usize {
        self.meta.r
    }
    /// Number of hidden coordinates (`m`).
    #[getter]
    fn num_hidden(&self) -> usize {
        self.meta.m
    }
    /// Total number of rotation axes.
    #[getter]
    fn num_axes(&self) -> usize {
        self.meta.axes
    }
    /// Total number of error/input lines.
    #[getter]
    fn num_lines(&self) -> usize {
        self.meta.lines
    }
    /// Packed detector bytes per shot (`ceil(num_detectors / 8)`).
    #[getter]
    fn det_bytes(&self) -> usize {
        self.meta.det_bytes
    }
    /// Packed observable bytes per shot (`ceil(num_observables / 8)`).
    #[getter]
    fn obs_bytes(&self) -> usize {
        self.meta.obs_bytes
    }
    /// True if backed by an `xdem 3` `FactoredXdem` (False for legacy `xdem 1` / Stim DEM).
    #[getter]
    fn is_v3(&self) -> bool {
        self.meta.is_v3
    }

    /// Sample `shots` shots.
    ///
    /// When `postselect is None`, returns `(dets, obs)` as Stim `b8` bit-packed `uint8` NumPy arrays.
    /// When `postselect` is `"all"` or a boolean/0-1 mask of length `num_detectors`,
    /// returns a `PsSampleResult` (which also unpacks as `dets, obs = res`).
    #[pyo3(signature = (shots, seed=0, threads=1, postselect=None))]
    fn sample<'py>(
        &mut self,
        py: Python<'py>,
        shots: usize,
        seed: u64,
        threads: usize,
        postselect: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let max_t = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1);
        let nt = threads.max(1).min(max_t);
        if let Some(ps_obj) = postselect {
            let flags = extract_ps_flags(ps_obj, self.meta.d)?;
            let inner = &mut self.inner;
            let (dets, obs, db, ob, attempts, passed, early) = py
                .detach(|| match inner {
                    SamplerInner::V3(s) => {
                        let out = s.sample_ps(shots, seed, nt, &flags)?;
                        Ok::<_, CoreError>((
                            out.dets,
                            out.obs,
                            out.det_bytes,
                            out.obs_bytes,
                            out.attempts,
                            out.passed,
                            out.early,
                        ))
                    }
                    SamplerInner::V1(s) => {
                        let out = s.sample_ps(shots, seed, nt, &flags, 0, false)?;
                        Ok::<_, CoreError>((
                            out.dets,
                            out.obs,
                            out.det_bytes,
                            out.obs_bytes,
                            out.counts.attempts,
                            out.counts.passed,
                            out.counts.early,
                        ))
                    }
                })
                .map_err(map_err)?;
            let n_pass = passed as usize;
            let res = PyPsSampleResult {
                dets: vec_to_pyarray2(py, dets, n_pass, db)?,
                obs: vec_to_pyarray2(py, obs, n_pass, ob)?,
                attempts,
                passed,
                early,
            };
            return Ok(Py::new(py, res)?.into_any());
        }

        check_sample_size(shots, self.meta.det_bytes, self.meta.obs_bytes)?;
        let inner = &mut self.inner;
        let (dets, obs, db, ob) = py
            .detach(|| match inner {
                SamplerInner::V3(s) => {
                    let out = s.sample(shots, seed, nt)?;
                    Ok::<_, CoreError>((out.dets, out.obs, out.det_bytes, out.obs_bytes))
                }
                SamplerInner::V1(s) => {
                    let out = s.sample(shots, seed, nt, 0, false)?;
                    Ok::<_, CoreError>((out.dets, out.obs, out.det_bytes, out.obs_bytes))
                }
            })
            .map_err(map_err)?;
        let d_arr = vec_to_pyarray2(py, dets, shots, db)?;
        let o_arr = vec_to_pyarray2(py, obs, shots, ob)?;
        Ok((d_arr, o_arr).into_pyobject(py)?.into_any().unbind())
    }

    /// Stream `shots` shots without materializing output arrays, returning `{"det_ones", "obs_ones", "hash"}`.
    ///
    /// Available only on `xdem 3` samplers (`is_v3 == True`).
    #[pyo3(signature = (shots, seed=0, threads=1))]
    fn sample_stats<'py>(
        &mut self,
        py: Python<'py>,
        shots: usize,
        seed: u64,
        threads: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let max_t = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1);
        let nt = threads.max(1).min(max_t);
        let inner = &mut self.inner;
        let st = py
            .detach(|| match inner {
                SamplerInner::V3(s) => s.sample_stats(shots, seed, nt),
                SamplerInner::V1(_) => Err(CoreError::InvalidArg(
                    "sample_stats is only available on xdem 3 models".into(),
                )),
            })
            .map_err(map_err)?;
        let d = PyDict::new(py);
        d.set_item("det_ones", st.det_ones)?;
        d.set_item("obs_ones", st.obs_ones)?;
        d.set_item("hash", st.hash)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "XdemSampler(backend={:?}, law={:?}, D={}, O={}, r={}, m={}, axes={}, lines={})",
            self.backend(),
            self.law_backend(),
            self.meta.d,
            self.meta.o,
            self.meta.r,
            self.meta.m,
            self.meta.axes,
            self.meta.lines
        )
    }
}

// -----------------------------------------------------------------------------
// CausalModel & CausalShot
// -----------------------------------------------------------------------------

/// Compiled `xdem 3` model prepared for step-by-step causal simulation and sparse queries.
#[pyclass(name = "CausalModel", module = "xtim")]
struct PyCausalModel {
    model: Arc<CausalModelV3>,
}

#[pymethods]
impl PyCausalModel {
    /// Compile a Stim circuit directly to a `CausalModel` (`handles=True` emits feedback handles).
    #[classmethod]
    #[pyo3(signature = (stim_text, handles=true, approximate_disjoint_errors=0.0))]
    fn compile(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        stim_text: &str,
        handles: bool,
        approximate_disjoint_errors: f64,
    ) -> PyResult<Self> {
        let approx = check_approx_disjoint(approximate_disjoint_errors)?;
        let opts = CompileV3Options {
            handles,
            approximate_disjoint_errors: approx,
            trace: false,
        };
        let cm = py
            .detach(|| CausalModelV3::compile_with_options(stim_text, opts))
            .map_err(map_err)?;
        Ok(Self {
            model: Arc::new(cm),
        })
    }

    /// Number of detectors (`D`).
    #[getter]
    fn num_detectors(&self) -> usize {
        self.model.num_detectors()
    }
    /// Number of logical observables (`O`).
    #[getter]
    fn num_observables(&self) -> usize {
        self.model.num_observables()
    }
    /// Total number of error/input lines.
    #[getter]
    fn num_lines(&self) -> usize {
        self.model.num_lines()
    }
    /// Total number of rotation axes.
    #[getter]
    fn num_axes(&self) -> usize {
        self.model.num_axes()
    }
    /// Number of external feedback handles.
    #[getter]
    fn num_handles(&self) -> usize {
        self.model.num_handles()
    }

    /// Draw one shot's fired noise line IDs from RNG stream position `pos`, returning `(lines, next_pos)`.
    fn sample_noise(&self, mut pos: u64) -> (Vec<u32>, u64) {
        let mut out = Vec::new();
        self.model.sample_noise(&mut pos, &mut out);
        (out, pos)
    }

    /// Start a new `CausalShot` seeded with `noise_lines` and coin-flip `seed`.
    #[pyo3(signature = (noise_lines=None, seed=0))]
    fn shot(&self, noise_lines: Option<Vec<u32>>, seed: u64) -> PyResult<PyCausalShot> {
        let lines = noise_lines.unwrap_or_default();
        check_line_ids(&lines, self.model.num_lines(), "CausalModel.shot")?;
        let model = Arc::clone(&self.model);
        // SAFETY: `model` is heap-allocated behind `Arc` (stable address) and stored after `shot`
        // so `shot` is strictly dropped before `_model`.
        let model_ref: &'static CausalModelV3 =
            unsafe { &*(Arc::as_ptr(&model) as *const CausalModelV3) };
        let shot = model_ref.shot(&lines, seed);
        Ok(PyCausalShot {
            shot,
            _model: model,
        })
    }

    /// Create a reusable sparse `Query` workspace sharing this model.
    fn query(&self) -> PyQuery {
        let model = Arc::clone(&self.model);
        let sc = model.query_scratch();
        PyQuery {
            model,
            scratch: sc,
            comp: SparseComposed::default(),
            law: SparseLaw::default(),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "CausalModel(D={}, O={}, axes={}, lines={}, handles={})",
            self.model.num_detectors(),
            self.model.num_observables(),
            self.model.num_axes(),
            self.model.num_lines(),
            self.model.num_handles()
        )
    }
}

/// Interactive single-shot causal simulator with incremental detector revelation and feedback handles.
#[pyclass(name = "CausalShot", module = "xtim")]
struct PyCausalShot {
    // Drop order is field declaration order: `shot` MUST stay before `_model`.
    shot: CausalShotV3<'static>,
    _model: Arc<CausalModelV3>,
}

#[pymethods]
impl PyCausalShot {
    /// Reset buffers and start a fresh shot with `noise_lines` and coin-flip `seed`.
    #[pyo3(signature = (noise_lines=None, seed=0))]
    fn restart(&mut self, noise_lines: Option<Vec<u32>>, seed: u64) -> PyResult<()> {
        let lines = noise_lines.unwrap_or_default();
        check_line_ids(&lines, self._model.num_lines(), "CausalShot.restart")?;
        self.shot.restart(&lines, seed);
        Ok(())
    }

    /// Reveal outcome bits `revealed_len..upto` from their exact conditional law.
    fn advance(&mut self, upto: usize) -> PyResult<()> {
        self.shot.advance(upto).map_err(map_err)
    }

    /// Reveal outcome bits `revealed_len..upto` using deterministic coin bits from packed `u64` `tape`.
    fn advance_tape(&mut self, upto: usize, tape: Vec<u64>) -> PyResult<()> {
        self.shot.advance_tape(upto, &tape).map_err(map_err)
    }

    /// Reveal all remaining detectors and observables (`advance(num_detectors + num_observables)`).
    fn finish(&mut self) -> PyResult<()> {
        self.shot.finish().map_err(map_err)
    }

    /// Toggle feedback handles by external handle ID (must act causally after revealed detectors).
    fn fire(&mut self, handle_ids: Vec<u32>) -> PyResult<()> {
        self.shot.fire(&handle_ids).map_err(map_err)
    }

    /// Toggle raw model lines by line ID (alias for `toggle_lines`).
    fn fire_lines(&mut self, line_ids: Vec<u32>) -> PyResult<()> {
        check_line_ids(&line_ids, self._model.num_lines(), "CausalShot.fire_lines")?;
        self.shot.fire_lines(&line_ids);
        Ok(())
    }

    /// Toggle raw model lines by line ID (involution: toggling twice cancels).
    fn toggle_lines(&mut self, line_ids: Vec<u32>) -> PyResult<()> {
        check_line_ids(
            &line_ids,
            self._model.num_lines(),
            "CausalShot.toggle_lines",
        )?;
        self.shot.toggle_lines(&line_ids);
        Ok(())
    }

    /// Read revealed outcome bit `j` (`0 <= j < revealed_len`).
    fn bit(&self, j: usize) -> PyResult<bool> {
        let rev = self.shot.revealed_len();
        if j >= rev {
            return Err(PyIndexError::new_err(format!(
                "CausalShot.bit: index {j} out of range (revealed_len = {rev})"
            )));
        }
        Ok(self.shot.bit(j))
    }

    /// Number of outcome bits revealed so far.
    #[getter]
    fn revealed_len(&self) -> usize {
        self.shot.revealed_len()
    }
    /// Number of fair coin flips drawn so far (revealed prefix probability is `2**-coins`).
    #[getter]
    fn coins(&self) -> u32 {
        self.shot.coins()
    }
    /// Number of causal prefix rebuilds triggered by later line toggles.
    #[getter]
    fn rebuilds(&self) -> u32 {
        self.shot.rebuilds()
    }

    /// Return sorted line IDs currently active (toggled an odd number of times).
    fn present_lines(&self) -> Vec<u32> {
        self.shot.present_lines()
    }

    /// Exact conditional probability that all observables equal 0 given all revealed detectors; ends the shot.
    fn observables_zero_probability(&mut self) -> PyResult<f64> {
        self.shot.observables_zero_probability().map_err(map_err)
    }

    /// Exact conditional probabilities for each target observable bit-vector (bool or 0/1) without ending the shot.
    fn observables_target_probabilities(&mut self, targets: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        let parsed = extract_targets(targets)?;
        self.shot
            .observables_target_probabilities(&parsed)
            .map_err(map_err)
    }

    fn __repr__(&self) -> String {
        let total = self._model.num_detectors() + self._model.num_observables();
        format!(
            "CausalShot(revealed={}/{}, coins={}, rebuilds={})",
            self.shot.revealed_len(),
            total,
            self.shot.coins(),
            self.shot.rebuilds()
        )
    }
}

// -----------------------------------------------------------------------------
// Query (zero-copy Arc<CausalModelV3> wrapper over QueryRef)
// -----------------------------------------------------------------------------

/// Reusable sparse fault-composition and outcome-law query workspace over an `xdem 3` model.
#[pyclass(name = "Query", module = "xtim")]
struct PyQuery {
    model: Arc<CausalModelV3>,
    scratch: QueryScratch,
    comp: SparseComposed,
    law: SparseLaw,
}

#[pymethods]
impl PyQuery {
    /// Number of detectors (`D`).
    #[getter]
    fn num_detectors(&self) -> usize {
        self.model.num_detectors()
    }
    /// Number of logical observables (`O`).
    #[getter]
    fn num_observables(&self) -> usize {
        self.model.num_observables()
    }
    /// Total number of error/input lines.
    #[getter]
    fn num_lines(&self) -> usize {
        self.model.num_lines()
    }
    /// Total number of rotation axes.
    #[getter]
    fn num_axes(&self) -> usize {
        self.model.num_axes()
    }
    /// Number of direct short-form `CCZ` gates, or `None` if unavailable.
    #[getter]
    fn short_gates(&self) -> Option<usize> {
        self.model.query().short_gates()
    }

    /// Probability of error/input `line`.
    fn line_prob(&self, line: usize) -> PyResult<f64> {
        let nl = self.model.num_lines();
        if line >= nl {
            return Err(PyValueError::new_err(format!(
                "Query.line_prob: line index {line} out of range (num_lines = {nl})"
            )));
        }
        Ok(self.model.query().line_prob(line))
    }

    /// Sorted detector/observable column indices directly flipped by `line`.
    fn line_flips(&self, line: usize) -> PyResult<Vec<u32>> {
        let nl = self.model.num_lines();
        if line >= nl {
            return Err(PyValueError::new_err(format!(
                "Query.line_flips: line index {line} out of range (num_lines = {nl})"
            )));
        }
        Ok(self.model.query().line_flips(line).to_vec())
    }

    /// Sorted detector/observable column indices in the image of resolved `axis`.
    fn axis_image(&self, axis: usize) -> PyResult<Vec<u32>> {
        let na = self.model.num_axes();
        if axis >= na {
            return Err(PyValueError::new_err(format!(
                "Query.axis_image: axis index {axis} out of range (num_axes = {na})"
            )));
        }
        Ok(self.model.query().axis_image(axis).to_vec())
    }

    /// Sparsely compose `lines`, returning `(flips, eta)` with nonzero `(axis, exp_mod_4)` pairs.
    fn compose_sparse(&mut self, lines: Vec<u32>) -> PyResult<(Vec<u32>, Vec<(u32, u8)>)> {
        self.model
            .query()
            .compose_sparse_into(&lines, &mut self.scratch, &mut self.comp)
            .map_err(map_err)?;
        Ok((self.comp.flips.clone(), self.comp.eta.clone()))
    }

    /// Sparsely compose `lines` using the contracted 3-rotation `CCZ` short form when available.
    fn compose_short(&mut self, lines: Vec<u32>) -> PyResult<(Vec<u32>, Vec<(u32, u8)>)> {
        self.model
            .query()
            .compose_short_into(&lines, &mut self.scratch, &mut self.comp)
            .map_err(map_err)?;
        Ok((self.comp.flips.clone(), self.comp.eta.clone()))
    }

    /// Return `(ccz_gate_id, leg_mask)` pairs hit by `lines` (requires `short_gates is not None`).
    fn short_legs(&mut self, lines: Vec<u32>) -> PyResult<Vec<(u32, u8)>> {
        check_line_ids(&lines, self.model.num_lines(), "Query.short_legs")?;
        let q = self.model.query();
        if q.short_gates().is_none() {
            return Err(PyValueError::new_err(
                "Query.short_legs requires a pure-CCZ circuit (short_gates is None)",
            ));
        }
        let mut out = Vec::new();
        q.short_legs_into(&lines, &mut self.scratch, &mut out);
        Ok(out)
    }

    /// Compute the exact sparse affine outcome law `offset + span(coins)` for `lines`.
    ///
    /// Returns `{"offset": list[int], "coins": list[list[int]], "rank": int}`.
    fn law_sparse<'py>(&mut self, py: Python<'py>, lines: Vec<u32>) -> PyResult<Bound<'py, PyDict>> {
        self.model
            .query()
            .law_sparse_into(&lines, &mut self.scratch, &mut self.law)
            .map_err(map_err)?;
        let d = PyDict::new(py);
        d.set_item("offset", self.law.offset.clone())?;
        d.set_item("coins", self.law.coins.clone())?;
        d.set_item("rank", self.law.rank())?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        let sg = match self.short_gates() {
            Some(n) => n.to_string(),
            None => "None".to_string(),
        };
        format!(
            "Query(D={}, O={}, axes={}, lines={}, short_gates={sg})",
            self.model.num_detectors(),
            self.model.num_observables(),
            self.model.num_axes(),
            self.model.num_lines()
        )
    }
}

// -----------------------------------------------------------------------------
// SparseMwpm (exact Sparse Blossom MWPM)
// -----------------------------------------------------------------------------

/// Exact Sparse Blossom minimum-weight perfect matching (MWPM) decoder with virtual boundary.
#[pyclass(name = "SparseMwpm", module = "xtim")]
struct PySparseMwpm {
    graph: SparseMwpmGraph,
    scratch: SparseMwpmScratch,
}

#[pymethods]
impl PySparseMwpm {
    /// Build a sparse MWPM graph from `(u, v, weight)` edges; pass `v=None` for a boundary edge.
    #[classmethod]
    fn from_edges(
        _cls: &Bound<'_, PyType>,
        n_nodes: usize,
        edges: Vec<(u32, Option<u32>, u32)>,
    ) -> PyResult<Self> {
        let mut raw = Vec::with_capacity(edges.len());
        for (idx, (u, v, w)) in edges.into_iter().enumerate() {
            if u == u32::MAX || v == Some(u32::MAX) {
                return Err(PyValueError::new_err(format!(
                    "SparseMwpm.from_edges: edge {idx} uses reserved sentinel vertex id {}; \
                     pass v=None for a boundary edge",
                    u32::MAX
                )));
            }
            raw.push((u, v.unwrap_or(u32::MAX), w));
        }
        let graph = SparseMwpmGraph::from_edges(n_nodes, &raw).map_err(map_err)?;
        Ok(Self {
            graph,
            scratch: SparseMwpmScratch::default(),
        })
    }

    /// Number of detector vertices in the graph.
    #[getter]
    fn num_nodes(&self) -> usize {
        self.graph.num_nodes()
    }
    /// Number of input edges supplied to `from_edges()`.
    #[getter]
    fn num_edges(&self) -> usize {
        self.graph.num_input_edges()
    }

    /// Decode active `detectors` into matched `(u, v)` pairs (`v=None` for boundary) and total weight.
    fn decode_pairs(&mut self, detectors: Vec<u32>) -> PyResult<(Vec<(u32, Option<u32>)>, u64)> {
        let mut pairs = Vec::new();
        let w = self
            .graph
            .decode_pairs(&detectors, &mut self.scratch, &mut pairs)
            .map_err(map_err)?;
        let out = pairs
            .into_iter()
            .map(|(u, v)| (u, if v == u32::MAX { None } else { Some(v) }))
            .collect();
        Ok((out, w))
    }

    /// Decode active `detectors` into matched input edge indices and total weight.
    ///
    /// Optional per-call `overrides=[(edge_id, weight), ...]` temporarily adjust edge weights;
    /// `mode` selects `'guided'` (default) or `'unguided'` path reconstruction.
    #[pyo3(signature = (detectors, overrides=None, mode="guided"))]
    fn decode_edges(
        &mut self,
        detectors: Vec<u32>,
        overrides: Option<Vec<(u32, u32)>>,
        mode: &str,
    ) -> PyResult<(Vec<u32>, u64)> {
        let ov = overrides.unwrap_or_default();
        let mut out = Vec::new();
        let w = if ov.is_empty() && mode == "guided" {
            self.graph
                .decode_edges(&detectors, &mut self.scratch, &mut out)
                .map_err(map_err)?
        } else {
            let pm = parse_path_mode(mode)?;
            self.graph
                .decode_edges_with_overrides_mode(
                    &detectors,
                    &ov,
                    pm,
                    &mut self.scratch,
                    &mut out,
                )
                .map_err(map_err)?
        };
        Ok((out, w))
    }

    /// Decode a batch of Stim `b8` bit-packed detector rows (`uint8[shots, det_bytes]`)
    /// with the GIL released. Returns `(edge_lists, weights)`.
    fn decode_batch(
        &mut self,
        py: Python<'_>,
        dets_packed: PyReadonlyArray2<'_, u8>,
    ) -> PyResult<(Vec<Vec<u32>>, Vec<u64>)> {
        let arr = dets_packed.as_array();
        let shots = arr.shape()[0];
        let nb = arr.shape()[1];
        let n_nodes = self.graph.num_nodes();
        if n_nodes > nb.saturating_mul(8) {
            return Err(PyValueError::new_err(format!(
                "decode_batch: dets_packed has {nb} bytes/row (< ceil({n_nodes}/8))"
            )));
        }
        let flat: Vec<u8> = if let Some(sl) = arr.as_slice() {
            sl.to_vec()
        } else {
            arr.iter().copied().collect()
        };
        let graph = &self.graph;
        let scratch = &mut self.scratch;
        py.detach(|| {
            let mut all_edges = Vec::with_capacity(shots);
            let mut weights = Vec::with_capacity(shots);
            let mut defects = Vec::new();
            for s in 0..shots {
                defects.clear();
                let row = &flat[s * nb..(s + 1) * nb];
                for (bi, &byte) in row.iter().enumerate() {
                    let mut m = byte;
                    while m != 0 {
                        let bit = bi * 8 + m.trailing_zeros() as usize;
                        m &= m - 1;
                        if bit < n_nodes {
                            defects.push(bit as u32);
                        }
                    }
                }
                let mut edges = Vec::new();
                let w = graph.decode_edges(&defects, scratch, &mut edges)?;
                all_edges.push(edges);
                weights.push(w);
            }
            Ok::<_, CoreError>((all_edges, weights))
        })
        .map_err(map_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "SparseMwpm(nodes={}, edges={})",
            self.graph.num_nodes(),
            self.graph.num_input_edges()
        )
    }
}

// -----------------------------------------------------------------------------
// Top-level compilation / analysis helpers
// -----------------------------------------------------------------------------

/// Compile a Stim-superset circuit directly to a factored `xdem 3` model (`FactoredXdem`).
#[pyfunction]
#[pyo3(signature = (stim_text, handles=false, approximate_disjoint_errors=0.0))]
fn compile_xdem3(
    py: Python<'_>,
    stim_text: &str,
    handles: bool,
    approximate_disjoint_errors: f64,
) -> PyResult<PyFactoredXdem> {
    let approx = check_approx_disjoint(approximate_disjoint_errors)?;
    let opts = CompileV3Options {
        handles,
        approximate_disjoint_errors: approx,
        trace: false,
    };
    let compiled = py
        .detach(|| compile_stim_to_xdem3(stim_text, opts))
        .map_err(map_err)?;
    Ok(PyFactoredXdem::from_parts(
        compiled.model,
        compiled.gates,
        compiled.pure_ccz,
    ))
}

/// Compile a Stim-superset circuit to flat legacy `xdem 1` text.
#[pyfunction]
#[pyo3(signature = (stim_text, approximate_disjoint_errors=0.0, require_canonical=false))]
fn compile_xdem1_text(
    py: Python<'_>,
    stim_text: &str,
    approximate_disjoint_errors: f64,
    require_canonical: bool,
) -> PyResult<String> {
    let approx = check_approx_disjoint(approximate_disjoint_errors)?;
    let opts = CompileOptions {
        approximate_disjoint_errors: approx,
        require_canonical,
        ..CompileOptions::default()
    };
    let res = py
        .detach(|| compile_stim_to_xdem_text(stim_text, opts))
        .map_err(map_err)?;
    Ok(res.text)
}

/// Internal helper backing `Circuit.detector_error_model_text(format="stim")`.
#[pyfunction]
#[pyo3(signature = (
    stim_text,
    approximate_disjoint_errors=0.0,
    decompose_errors=false,
    ignore_decomposition_failures=false,
    drop_gauge_observables=false,
    clifford_cutoff=2,
    erasure=false,
    require_canonical=false,
))]
#[allow(clippy::too_many_arguments)]
fn export_dem_py<'py>(
    py: Python<'py>,
    stim_text: &str,
    approximate_disjoint_errors: f64,
    decompose_errors: bool,
    ignore_decomposition_failures: bool,
    drop_gauge_observables: bool,
    clifford_cutoff: i32,
    erasure: bool,
    require_canonical: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let approx = check_approx_disjoint(approximate_disjoint_errors)?;
    let opts = DemOptions {
        format: DemFormat::Stim,
        approximate_disjoint_errors: approx,
        decompose_errors,
        ignore_decomposition_failures,
        drop_gauge_observables,
        clifford_cutoff,
        erasure,
        require_canonical,
        ..DemOptions::default()
    };
    let r = py.detach(|| export_dem(stim_text, &opts)).map_err(map_err)?;
    let d = PyDict::new(py);
    d.set_item("dem", r.dem)?;
    d.set_item("extended", r.extended)?;
    d.set_item("num_detectors", r.d)?;
    d.set_item("num_observables", r.o)?;
    d.set_item("dropped_observables", r.dropped_observables)?;
    d.set_item("clifford_faults", r.clifford_faults)?;
    d.set_item("clifford_dropped_mass", r.clifford_dropped_mass)?;
    Ok(d)
}

/// Parse `stim_text` and return `(num_qubits, num_detectors, num_observables)`.
#[pyfunction]
fn parse_circuit_info(stim_text: &str) -> PyResult<(usize, usize, usize)> {
    let ps = parse_stim_circuit(stim_text).map_err(map_err)?;
    let n_obs = ps
        .observables
        .keys()
        .next_back()
        .map(|&k| k + 1)
        .unwrap_or(0);
    Ok((ps.num_user_qubits, ps.detectors.len(), n_obs))
}

/// Partition detectors and observables into deterministic vs. gauge sets algebraically.
#[pyfunction]
#[pyo3(name = "detector_determinism")]
fn detector_determinism_py<'py>(py: Python<'py>, stim_text: &str) -> PyResult<Bound<'py, PyDict>> {
    let r = py
        .detach(|| {
            let ps = parse_stim_circuit(stim_text)?;
            detector_determinism_from_parsed(&ps)
        })
        .map_err(map_err)?;
    let d = PyDict::new(py);
    d.set_item("num_detectors", r.num_detectors)?;
    d.set_item("num_observables", r.num_observables)?;
    d.set_item("deterministic_detectors", r.deterministic_detectors)?;
    d.set_item("gauge_detectors", r.gauge_detectors)?;
    d.set_item("deterministic_observables", r.deterministic_observables)?;
    d.set_item("gauge_observables", r.gauge_observables)?;
    d.set_item("detector_parity", r.detector_parity)?;
    d.set_item("observable_parity", r.observable_parity)?;
    Ok(d)
}

/// Check canonical single-stage form, returning `(is_canonical, reason_or_none)`.
#[pyfunction]
#[pyo3(name = "canonical_report")]
fn canonical_report_py(py: Python<'_>, stim_text: &str) -> PyResult<(bool, Option<String>)> {
    let r = py
        .detach(|| {
            let ps = parse_stim_circuit(stim_text)?;
            canonical_report_from_parsed(&ps)
        })
        .map_err(map_err)?;
    Ok((r.is_none(), r))
}

/// Algebraically inspect the noiseless output state on `qubits` (or inferred unmeasured output qubits).
#[pyfunction]
#[pyo3(name = "output_state", signature = (stim_text, qubits=None, check_only=false))]
fn output_state_py<'py>(
    py: Python<'py>,
    stim_text: &str,
    qubits: Option<Vec<usize>>,
    check_only: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (qs, r) = py
        .detach(|| {
            let ps = parse_stim_circuit(stim_text)?;
            let qs = qubits.unwrap_or_else(|| output_candidates(&ps));
            let r = analyze_output_from_parsed(&ps, &qs, !check_only)?;
            Ok::<_, CoreError>((qs, r))
        })
        .map_err(map_err)?;
    let d = PyDict::new(py);
    d.set_item("qubits", qs)?;
    d.set_item("verdict", format!("{:?}", r.verdict))?;
    d.set_item("deterministic", r.verdict == OutputVerdict::Deterministic)?;
    if !r.reject_reason.is_empty() {
        d.set_item("reason", r.reject_reason)?;
    }
    if r.verdict == OutputVerdict::Deterministic && !check_only {
        let fmt_list = |xs: &[xtim_rs::Pauli]| -> PyResult<Bound<'py, PyList>> {
            let items: Vec<(i8, String)> = xs
                .iter()
                .map(|p| (hermitian_sign(p).unwrap_or(0), p.to_label(false)))
                .collect();
            PyList::new(py, items)
        };
        d.set_item("rotations", fmt_list(&r.rotations)?)?;
        d.set_item("pauli_stabilizers", fmt_list(&r.pauli_stabilizers)?)?;
        d.set_item("clifford_paulis", fmt_list(&r.clifford_paulis)?)?;
    }
    Ok(d)
}

/// Resolve `IF` branch blocks in `stim_text` using decision `bits`, returning branch-free Stim text.
#[pyfunction]
#[pyo3(name = "resolve_branches")]
fn resolve_branches_py(py: Python<'_>, stim_text: &str, bits: Vec<u8>) -> PyResult<String> {
    py.detach(|| resolve_branches_text(stim_text, &bits))
        .map_err(map_err)
}

#[pymodule]
fn _xtim(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("XtimError", py.get_type::<XtimError>())?;
    m.add("XtimParseError", py.get_type::<XtimParseError>())?;
    m.add("XtimXdemError", py.get_type::<XtimXdemError>())?;
    m.add("XtimDemError", py.get_type::<XtimDemError>())?;
    m.add_class::<PyFactoredXdem>()?;
    m.add_class::<PyScorer>()?;
    m.add_class::<PyPsSampleResult>()?;
    m.add_class::<PyXdemSampler>()?;
    m.add_class::<PyCausalModel>()?;
    m.add_class::<PyCausalShot>()?;
    m.add_class::<PyQuery>()?;
    m.add_class::<PySparseMwpm>()?;
    m.add_function(wrap_pyfunction!(compile_xdem3, m)?)?;
    m.add_function(wrap_pyfunction!(compile_xdem1_text, m)?)?;
    m.add_function(wrap_pyfunction!(export_dem_py, m)?)?;
    m.add_function(wrap_pyfunction!(parse_circuit_info, m)?)?;
    m.add_function(wrap_pyfunction!(detector_determinism_py, m)?)?;
    m.add_function(wrap_pyfunction!(canonical_report_py, m)?)?;
    m.add_function(wrap_pyfunction!(output_state_py, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_branches_py, m)?)?;
    Ok(())
}
