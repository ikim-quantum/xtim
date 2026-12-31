use std::fmt;

/// Error returned by xdem parsing, sampling, scoring, or stim-to-xdem compilation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum XtimError {
    /// `.xdem` or `.dem` file syntax or header/operator consistency refusal.
    XdemFile(String),
    /// Invalid arguments or out-of-range indices.
    InvalidArg(String),
    /// Allocation or capacity limit exceeded.
    Capacity(String),
    /// Stim circuit parse error.
    StimParse(String),
    /// Compiler refusal (non-commuting axes, nondeterministic detector/observable, unsupported construct).
    Compile {
        message: String,
        nondeterministic_targets: Vec<String>,
        nondeterministic_expectations: Vec<u64>, // f64::to_bits for Eq
    },
    /// Internal invariant violation (should never happen on valid inputs).
    Internal(String),
}

impl XtimError {
    pub fn xdem_file(line: usize, msg: impl Into<String>) -> Self {
        Self::XdemFile(format!("xdem: line {line}: {}", msg.into()))
    }

    pub fn compile(msg: impl Into<String>) -> Self {
        Self::Compile {
            message: msg.into(),
            nondeterministic_targets: Vec::new(),
            nondeterministic_expectations: Vec::new(),
        }
    }

    pub fn compile_nondet(
        msg: impl Into<String>,
        targets: Vec<String>,
        expectations: Vec<f64>,
    ) -> Self {
        Self::Compile {
            message: msg.into(),
            nondeterministic_targets: targets,
            nondeterministic_expectations: expectations.into_iter().map(f64::to_bits).collect(),
        }
    }
}

impl fmt::Display for XtimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::XdemFile(s)
            | Self::InvalidArg(s)
            | Self::Capacity(s)
            | Self::StimParse(s)
            | Self::Internal(s) => f.write_str(s),
            Self::Compile { message, .. } => f.write_str(message),
        }
    }
}

impl std::error::Error for XtimError {}

pub type Result<T> = std::result::Result<T, XtimError>;
