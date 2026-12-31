//! `.xdem` v1 and conventional Stim DEM parser, §3.5 validator, canonical emitter, cocycle compose, and law.

use std::fmt::{self, Write as _};

use crate::bits::{any_word, bit_at, highest, set_bit, words_for, Bits};
use crate::error::{Result, XtimError};

pub const MAX_COLUMNS: i64 = (1i64 << 31) - 1;
const INT_MAX: i64 = (1i64 << 31) - 1;
const SHIFT_SAT: i64 = 1i64 << 61;
const OBS_TAG: i64 = 1i64 << 40;

const LINE_FIELDS: [&str; 3] = ["x", "rot", "late"];
const AXIS_FIELDS: [&str; 4] = ["sign", "img", "gauge", "hidden"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rot {
    pub axis: i32,
    pub e: u8, // 1 (+Q) or 3 (-Q)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Axis {
    pub img: Bits,
    pub k: Vec<u64>,      // kappa: gauge-qubit bits (r bits)
    pub hidden: Vec<i32>, // sigma: hidden-syndrome qubit ids, ascending
    pub b: u8,            // bhat (sign -)
}

/// Read-only view over file axes plus optional extra axes (e.g. `K`'s strings in optimal scoring).
pub struct AxisView<'a> {
    pub base: &'a [Axis],
    pub extra: &'a [Axis],
}

impl<'a> AxisView<'a> {
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.base.len() + self.extra.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline(always)]
    pub fn get(&self, a: usize) -> &'a Axis {
        if a < self.base.len() {
            &self.base[a]
        } else {
            &self.extra[a - self.base.len()]
        }
    }
}

/// Parsed `.xdem` v1 or conventional Stim `.dem` file in flat CSR layout.
#[derive(Debug, Clone, Default)]
pub struct XdemFile {
    pub extended: bool,
    pub d: usize,
    pub o: usize,
    pub r: usize,
    pub m: usize,
    pub tc: usize,
    pub axes: Vec<Axis>,
    pub p: Vec<f64>,
    pub flip_off: Vec<u64>,
    pub flip_cols: Vec<i32>,
    pub tau_off: Vec<u64>,
    pub tau_ax: Vec<i32>,
    pub rot_off: Vec<u64>,
    pub rot: Vec<Rot>,
    pub late_off: Vec<u64>,
    pub late: Vec<Rot>,
    pub src_line: Vec<i32>,
}

impl XdemFile {
    #[inline(always)]
    pub fn num_lines(&self) -> usize {
        self.p.len()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Composed {
    pub flip: Bits,
    pub tau: Vec<u64>,
    pub eta: Vec<(usize, u8)>, // (axis, eta mod 4), nonzero, ascending axis
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Law {
    pub offset: Bits,
    pub coins: Vec<Bits>, // RREF, descending pivot
}

#[derive(Debug, Default)]
pub struct LawScratch {
    pub off: Vec<u64>,
    pub coins: Vec<u64>,
    pub rank: usize,
    odd: Vec<usize>,
    odd_e: Vec<u8>,
    piv: Vec<usize>,
    crow: Vec<usize>,
    prow: Vec<usize>,
    brow: Vec<usize>,
    rows: Vec<u64>,
    cols: Vec<u64>,
    basis: Vec<u64>,
    lo: Vec<u64>,
    hi: Vec<u64>,
    bb: Vec<u64>,
    pm: Vec<u64>,
    bpm: Vec<u64>,
    u: Vec<u64>,
    ord: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct LawSummary {
    pub offset: Bits,
    pub coins: Vec<Bits>,
    pub accept: f64,
    pub obs_one: Vec<f64>,
    pub obs_all_zero: f64,
}

/// Append an `f64` formatted identically to C `snprintf(..., "%.<prec>g", v)` with zero heap allocations.
pub fn push_g(out: &mut String, v: f64, prec: usize) {
    if v == 0.0 {
        out.push_str(if v.is_sign_negative() { "-0" } else { "0" });
        return;
    }
    struct StackBuf {
        buf: [u8; 48],
        len: usize,
    }
    impl fmt::Write for StackBuf {
        #[inline]
        fn write_str(&mut self, s: &str) -> fmt::Result {
            let b = s.as_bytes();
            let n = b.len().min(self.buf.len() - self.len);
            self.buf[self.len..self.len + n].copy_from_slice(&b[..n]);
            self.len += n;
            Ok(())
        }
    }
    if !v.is_finite() {
        out.push_str(if v.is_nan() {
            "nan"
        } else if v.is_sign_negative() {
            "-inf"
        } else {
            "inf"
        });
        return;
    }
    let neg = v.is_sign_negative();
    let av = v.abs();
    let frac = prec.clamp(1, 24).saturating_sub(1);
    let mut sb = StackBuf {
        buf: [0u8; 48],
        len: 0,
    };
    let _ = write!(sb, "{av:.frac$e}");
    let s = &sb.buf[..sb.len];
    let e_pos = s.iter().position(|&b| b == b'e').unwrap();
    let mant = &s[..e_pos];
    let exp_bytes = &s[e_pos + 1..];
    let (exp_neg, exp_digits) = if !exp_bytes.is_empty() && exp_bytes[0] == b'-' {
        (true, &exp_bytes[1..])
    } else if !exp_bytes.is_empty() && exp_bytes[0] == b'+' {
        (false, &exp_bytes[1..])
    } else {
        (false, exp_bytes)
    };
    let mut exp_abs = 0i32;
    for &b in exp_digits {
        exp_abs = exp_abs * 10 + (b - b'0') as i32;
    }
    let exp = if exp_neg { -exp_abs } else { exp_abs };

    let mut digits = [0u8; 32];
    let mut dlen = 0usize;
    for &b in mant {
        if b != b'.' {
            digits[dlen] = b;
            dlen += 1;
        }
    }
    let mut sig = dlen;
    while sig > 1 && digits[sig - 1] == b'0' {
        sig -= 1;
    }
    let mut tmp = [0u8; 48];
    let mut tlen = 0usize;
    if neg {
        tmp[tlen] = b'-';
        tlen += 1;
    }
    if (-4..(prec as i32)).contains(&exp) {
        if exp < 0 {
            tmp[tlen] = b'0';
            tmp[tlen + 1] = b'.';
            tlen += 2;
            let z = (-exp - 1) as usize;
            tmp[tlen..tlen + z].fill(b'0');
            tlen += z;
            tmp[tlen..tlen + sig].copy_from_slice(&digits[..sig]);
            tlen += sig;
        } else {
            let int_digits = (exp + 1) as usize;
            if int_digits >= sig {
                tmp[tlen..tlen + sig].copy_from_slice(&digits[..sig]);
                tlen += sig;
                let z = int_digits - sig;
                tmp[tlen..tlen + z].fill(b'0');
                tlen += z;
            } else {
                tmp[tlen..tlen + int_digits].copy_from_slice(&digits[..int_digits]);
                tlen += int_digits;
                tmp[tlen] = b'.';
                tlen += 1;
                let rem = sig - int_digits;
                tmp[tlen..tlen + rem].copy_from_slice(&digits[int_digits..sig]);
                tlen += rem;
            }
        }
    } else {
        tmp[tlen] = digits[0];
        tlen += 1;
        if sig > 1 {
            tmp[tlen] = b'.';
            tlen += 1;
            tmp[tlen..tlen + sig - 1].copy_from_slice(&digits[1..sig]);
            tlen += sig - 1;
        }
        tmp[tlen] = b'e';
        tmp[tlen + 1] = if exp < 0 { b'-' } else { b'+' };
        tlen += 2;
        let ea = exp.unsigned_abs();
        if ea >= 100 {
            tmp[tlen] = b'0' + (ea / 100) as u8;
            tmp[tlen + 1] = b'0' + ((ea / 10) % 10) as u8;
            tmp[tlen + 2] = b'0' + (ea % 10) as u8;
            tlen += 3;
        } else {
            tmp[tlen] = b'0' + (ea / 10) as u8;
            tmp[tlen + 1] = b'0' + (ea % 10) as u8;
            tlen += 2;
        }
    }
    // SAFETY: tmp[..tlen] contains only ASCII bytes.
    out.push_str(unsafe { std::str::from_utf8_unchecked(&tmp[..tlen]) });
}

/// Append an `f64` formatted identically to C `snprintf(..., "%.17g", v)`.
#[inline]
pub fn push_g17(out: &mut String, v: f64) {
    push_g(out, v, 17);
}

/// Append an `f64` formatted identically to C `snprintf(..., "%.19g", v)`.
#[inline]
pub fn push_g19(out: &mut String, v: f64) {
    push_g(out, v, 19);
}

/// Format an `f64` identically to C `snprintf(..., "%.<prec>g", v)`.
pub fn format_g(v: f64, prec: usize) -> String {
    let mut out = String::with_capacity(prec + 10);
    push_g(&mut out, v, prec);
    out
}

/// Format an `f64` identically to C `snprintf(..., "%.17g", v)`.
#[inline]
pub fn format_g17(v: f64) -> String {
    format_g(v, 17)
}

/// Format an `f64` identically to C `snprintf(..., "%.19g", v)` (Stim detector coordinates).
#[inline]
pub fn format_g19(v: f64) -> String {
    format_g(v, 19)
}

#[inline(always)]
fn is_ws(b: u8) -> bool {
    b == b' ' || b == b'\t'
}

struct Item<'a> {
    lineno: usize,
    body: &'a str,
}

struct Head<'a> {
    name: &'a str,
    tag: &'a str,
    args: &'a str,
    rest: &'a str,
    has_tag: bool,
    has_args: bool,
}

fn parse_head(b: &str) -> Option<Head<'_>> {
    let bytes = b.as_bytes();
    let mut i = 0;
    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
        i += 1;
    }
    if i == 0 {
        return None;
    }
    let name = &b[..i];
    let mut has_tag = false;
    let mut tag = "";
    let mut has_args = false;
    let mut args = "";
    if i < bytes.len() && bytes[i] == b'[' {
        let e = b[i..].find(']')? + i;
        has_tag = true;
        tag = &b[i + 1..e];
        i = e + 1;
    }
    if i < bytes.len() && bytes[i] == b'(' {
        let e = b[i..].find(')')? + i;
        has_args = true;
        args = &b[i + 1..e];
        i = e + 1;
    }
    if i < bytes.len() && !is_ws(bytes[i]) {
        return None;
    }
    Some(Head {
        name,
        tag,
        args,
        rest: &b[i..],
        has_tag,
        has_args,
    })
}

fn split_ws<'a>(s: &'a str, out: &mut Vec<&'a str>) {
    out.clear();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && is_ws(bytes[i]) {
            i += 1;
        }
        let b = i;
        while i < bytes.len() && !is_ws(bytes[i]) {
            i += 1;
        }
        if i > b {
            out.push(&s[b..i]);
        }
    }
}

fn split_ws_ranges(s: &str, out: &mut Vec<(usize, usize)>) {
    out.clear();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && is_ws(bytes[i]) {
            i += 1;
        }
        let b = i;
        while i < bytes.len() && !is_ws(bytes[i]) {
            i += 1;
        }
        if i > b {
            out.push((b, i));
        }
    }
}

/// 64-slot direct-mapped exact-byte cache for parsed `error(p)` probabilities.
/// Avoids repeated `str::parse::<f64>()` across lines sharing the same physical noise rate.
struct ProbCache {
    keys: [[u8; 32]; 64],
    lens: [u8; 64],
    vals: [f64; 64],
}

impl ProbCache {
    fn new() -> Self {
        Self {
            keys: [[0u8; 32]; 64],
            lens: [0u8; 64],
            vals: [0.0; 64],
        }
    }

    #[inline(always)]
    fn slot(bytes: &[u8]) -> usize {
        let len = bytes.len();
        let mut h = (len as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        if len >= 8 {
            let head = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            let tail = u64::from_ne_bytes(bytes[len - 8..].try_into().unwrap());
            h ^= head.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ tail;
        } else {
            for &b in bytes {
                h = h.wrapping_mul(0x100_0000_01B3) ^ (b as u64);
            }
        }
        ((h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 58) as usize
    }

    #[inline(always)]
    fn get_bytes(&self, bytes: &[u8]) -> Option<f64> {
        let len = bytes.len();
        if len == 0 || len > 32 {
            return None;
        }
        let sl = Self::slot(bytes);
        if self.lens[sl] as usize == len && &self.keys[sl][..len] == bytes {
            Some(self.vals[sl])
        } else {
            None
        }
    }

    #[inline(always)]
    fn get(&self, s: &str) -> Option<f64> {
        self.get_bytes(s.as_bytes())
    }

    #[inline(always)]
    fn put_bytes(&mut self, bytes: &[u8], v: f64) {
        let len = bytes.len();
        if len == 0 || len > 32 {
            return;
        }
        let sl = Self::slot(bytes);
        self.keys[sl][..len].copy_from_slice(bytes);
        self.lens[sl] = len as u8;
        self.vals[sl] = v;
    }

    #[inline(always)]
    fn put(&mut self, s: &str, v: f64) {
        self.put_bytes(s.as_bytes(), v);
    }
}

#[inline(always)]
pub(crate) fn pow2_neg(k: usize) -> f64 {
    if k <= 1022 {
        f64::from_bits(((1023 - k) as u64) << 52)
    } else {
        2.0f64.powi(-(k as i32))
    }
}

fn stim_args(mut a: &str, out: &mut Vec<f64>) -> bool {
    out.clear();
    loop {
        let (x_raw, more) = match a.find(',') {
            Some(e) => {
                let head = &a[..e];
                a = &a[e + 1..];
                (head, true)
            }
            None => (a, false),
        };
        let x = x_raw.trim_matches(|c| c == ' ' || c == '\t');
        if x.len() > 63 {
            return false;
        }
        if x.is_empty() {
            out.push(0.0);
        } else {
            if !x
                .bytes()
                .all(|c| c.is_ascii_digit() || matches!(c, b'.' | b'e' | b'E' | b'+' | b'-'))
            {
                return false;
            }
            let Ok(v) = x.parse::<f64>() else {
                return false;
            };
            if !v.is_finite() {
                return false;
            }
            out.push(v);
        }
        if !more {
            return true;
        }
    }
}

#[inline(always)]
fn dl_prefix(k: &str) -> Option<u8> {
    let b = *k.as_bytes().first()?;
    match b {
        b'd' | b'D' => Some(b'D'),
        b'l' | b'L' => Some(b'L'),
        _ => None,
    }
}

fn axis_list(comb: &[u64]) -> String {
    let mut s = String::new();
    for (w, &word) in comb.iter().enumerate() {
        let mut x = word;
        while x != 0 {
            let bit = x.trailing_zeros() as usize;
            x &= x - 1;
            if !s.is_empty() {
                s.push(' ');
            }
            let _ = write!(s, "Q{}", w * 64 + bit);
        }
    }
    s
}

/// GF(2) lowest-bit row elimination carrying extra + combination words.
struct Elim {
    kw: usize,
    tw: usize,
    nrow: usize,
    rows: Vec<u64>,
    prow: Vec<i32>,
}

impl Elim {
    fn new(key_bits: usize, kw: usize, carried: usize, aw: usize) -> Self {
        Self {
            kw,
            tw: kw + carried + aw,
            nrow: 0,
            rows: Vec::new(),
            prow: vec![-1; key_bits],
        }
    }

    fn reduce_or_insert(&mut self, v: &mut [u64]) -> bool {
        for w in 0..self.kw {
            while v[w] != 0 {
                let p = w * 64 + v[w].trailing_zeros() as usize;
                let r = self.prow[p];
                if r < 0 {
                    self.prow[p] = self.nrow as i32;
                    self.nrow += 1;
                    self.rows.extend_from_slice(&v[..self.tw]);
                    return false;
                }
                let base = (r as usize) * self.tw;
                let b = &self.rows[base..base + self.tw];
                for t in w..self.tw {
                    v[t] ^= b[t];
                }
            }
        }
        true
    }
}

struct Reader<'a> {
    text: &'a str,
    items: Vec<Item<'a>>,
    has_braces: bool,
    f: XdemFile,
    ext: bool,
    header_line: usize,
    shift: i64,
    seen_error: bool,
    max_det: i64,
    max_obs: i64,
    max_line: usize,
    axis_line: Vec<usize>,
    pend: Vec<i64>,
    pend_off: Vec<u64>,
    tok: Vec<&'a str>,
    tgt: Vec<i64>,
    args: Vec<f64>,
    prob_cache: ProbCache,
}

impl<'a> Reader<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            text,
            items: Vec::new(),
            has_braces: false,
            f: XdemFile::default(),
            ext: false,
            header_line: 0,
            shift: 0,
            seen_error: false,
            max_det: -1,
            max_obs: -1,
            max_line: 0,
            axis_line: Vec::new(),
            pend: Vec::new(),
            pend_off: vec![0],
            tok: Vec::new(),
            tgt: Vec::new(),
            args: Vec::new(),
            prob_cache: ProbCache::new(),
        }
    }

    fn split_lines(&mut self) {
        let bytes = self.text.as_bytes();
        let n = bytes.len();
        let mut pos = 0;
        let mut lineno = 0;
        let mut has_braces = false;
        while pos < n {
            let nl = bytes[pos..]
                .iter()
                .position(|&b| b == b'\n')
                .map_or(n, |p| pos + p);
            let mut e = nl;
            if e > pos && bytes[e - 1] == b'\r' {
                e -= 1;
            }
            lineno += 1;
            let mut b = pos;
            while b < e && is_ws(bytes[b]) {
                b += 1;
            }
            let mut in_tag = false;
            let mut c = e;
            let mut line_brace = false;
            for i in b..e {
                match bytes[i] {
                    b'[' => in_tag = true,
                    b']' => in_tag = false,
                    b'#' if !in_tag => {
                        c = i;
                        break;
                    }
                    b'{' | b'}' => line_brace = true,
                    _ => {}
                }
            }
            if c != e {
                while c > b && is_ws(bytes[c - 1]) {
                    c -= 1;
                }
            }
            let mut t = c;
            while t > b && is_ws(bytes[t - 1]) {
                t -= 1;
            }
            if t > b {
                has_braces |= line_brace;
                self.items.push(Item {
                    lineno,
                    body: &self.text[b..c],
                });
            }
            pos = nl + 1;
        }
        self.has_braces = has_braces;
    }

    fn recognize_v1(&self) -> Result<()> {
        if !self.text.contains("dc:") && !self.text.contains("6463") {
            return Ok(());
        }
        for it in &self.items {
            let Some(h) = parse_head(it.body) else {
                continue;
            };
            let mut v1 = h.has_tag && h.tag.starts_with("dc:");
            if !v1 && h.has_args && h.name.eq_ignore_ascii_case("shift_detectors") {
                let first = h.args.split(',').next().unwrap_or("").trim();
                if let Ok(val) = first.parse::<f64>() {
                    v1 = val == 6463.0;
                }
            }
            if v1 {
                return Err(XtimError::xdem_file(
                    it.lineno,
                    "dc-DEM v1 file: re-export the circuit with format=\"xdem\" (an xdem cannot be built from a v1 file: it lacks the strict tau and the hidden-syndrome register)",
                ));
            }
        }
        Ok(())
    }

    fn canonical_spacing(it: &Item<'a>) -> Result<()> {
        let bytes = it.body.as_bytes();
        for i in 0..bytes.len() {
            if bytes[i] == b'\t' {
                return Err(XtimError::xdem_file(
                    it.lineno,
                    "tab (tokens are separated by single spaces)",
                ));
            }
            if bytes[i] == b' ' && i + 1 < bytes.len() && bytes[i + 1] == b' ' {
                return Err(XtimError::xdem_file(it.lineno, "double space"));
            }
        }
        if bytes.last() == Some(&b' ') {
            return Err(XtimError::xdem_file(it.lineno, "trailing space"));
        }
        Ok(())
    }

    #[inline]
    fn int_token(&self, digits: &str, line: usize, what: &str, whole: &str) -> Result<Option<i64>> {
        let bytes = digits.as_bytes();
        if bytes.is_empty() {
            return Ok(None);
        }
        let mut v = 0i64;
        let mut over = false;
        for &b in bytes {
            if !b.is_ascii_digit() {
                return Ok(None);
            }
            if !over {
                v = v * 10 + (b - b'0') as i64;
                if v > INT_MAX {
                    over = true;
                }
            }
        }
        if self.ext && (over || (bytes.len() > 1 && bytes[0] == b'0')) {
            return Err(XtimError::xdem_file(
                line,
                format!("non-canonical integer '{digits}'"),
            ));
        }
        if over {
            return Err(XtimError::xdem_file(
                line,
                format!("{what} '{whole}' exceeds 2^31 - 1"),
            ));
        }
        Ok(Some(v))
    }

    fn header(&mut self, it: &Item<'a>) -> Result<()> {
        self.header_line = it.lineno;
        Self::canonical_spacing(it)?;
        split_ws(it.body, &mut self.tok);
        let ln = it.lineno;
        if self.tok.len() < 2 {
            return Err(XtimError::xdem_file(
                ln,
                "header field missing (expected the version after 'xdem')",
            ));
        }
        let Some(v) = self.int_token(self.tok[1], ln, "version", self.tok[1])? else {
            return Err(XtimError::xdem_file(
                ln,
                format!("unknown xdem version {}", self.tok[1]),
            ));
        };
        if v != 1 {
            return Err(XtimError::xdem_file(ln, format!("unknown xdem version {v}")));
        }
        let names = ["detectors", "observables", "gauge", "hidden", "tc"];
        let mut val = [0i64; 5];
        for (f, &name) in names.iter().enumerate() {
            let i = 2 + 2 * f;
            if i >= self.tok.len() {
                return Err(XtimError::xdem_file(
                    ln,
                    format!("header field missing (expected '{name}')"),
                ));
            }
            if self.tok[i] != name {
                return Err(XtimError::xdem_file(
                    ln,
                    format!("header field '{}' (expected '{name}')", self.tok[i]),
                ));
            }
            if i + 1 >= self.tok.len() {
                return Err(XtimError::xdem_file(
                    ln,
                    format!("header field '{name}' has no value"),
                ));
            }
            let tok_v = self.tok[i + 1];
            let Some(parsed) = self.int_token(tok_v, ln, name, tok_v)? else {
                return Err(XtimError::xdem_file(
                    ln,
                    format!("header field '{name}' has a bad value '{tok_v}'"),
                ));
            };
            val[f] = parsed;
        }
        if self.tok.len() > 12 {
            return Err(XtimError::xdem_file(
                ln,
                format!(
                    "header field '{}' (expected the end of the line)",
                    self.tok[12]
                ),
            ));
        }
        if val[0] + val[1] > MAX_COLUMNS {
            return Err(XtimError::xdem_file(
                ln,
                format!("{} readout columns exceed 2^31 - 1", val[0] + val[1]),
            ));
        }
        self.f.d = val[0] as usize;
        self.f.o = val[1] as usize;
        self.f.r = val[2] as usize;
        self.f.m = val[3] as usize;
        self.f.tc = val[4] as usize;
        Ok(())
    }

    fn axis(&mut self, it: &Item<'a>, h: &Head<'a>) -> Result<()> {
        let ln = it.lineno;
        if !self.ext {
            return Err(XtimError::xdem_file(ln, "axis line in a file with no xdem header"));
        }
        if self.seen_error {
            return Err(XtimError::xdem_file(ln, "axis line after the first error line"));
        }
        Self::canonical_spacing(it)?;
        if h.has_tag {
            return Err(XtimError::xdem_file(ln, "tags are not part of xdem 1"));
        }
        if h.has_args {
            return Err(XtimError::xdem_file(ln, "an axis line takes no arguments"));
        }
        split_ws(h.rest, &mut self.tok);
        if self.tok.is_empty() {
            return Err(XtimError::xdem_file(ln, "axis line without an axis id"));
        }
        let id = self.tok[0];
        let a = if id.len() > 1 && id.as_bytes()[0] == b'Q' {
            self.int_token(&id[1..], ln, "axis id", id)?
        } else {
            None
        };
        let Some(a) = a else {
            return Err(XtimError::xdem_file(ln, format!("bad axis id '{id}'")));
        };
        if a as usize != self.f.axes.len() {
            return Err(XtimError::xdem_file(
                ln,
                format!(
                    "axis Q{a} out of order (expected Q{})",
                    self.f.axes.len()
                ),
            ));
        }
        let mut ax = Axis {
            img: Bits::zeros(self.f.d + self.f.o),
            k: vec![0u64; words_for(self.f.r)],
            hidden: Vec::new(),
            b: 0,
        };
        let mut cur: i32 = -1;
        let mut next: i32 = 0;
        let mut cnt = 0usize;
        let mut prev: i64 = -1;

        let check_close = |cur: i32, cnt: usize| -> Result<()> {
            if cur == 0 && cnt == 0 {
                return Err(XtimError::xdem_file(ln, "sign takes only '-'"));
            }
            if cur > 0 && cnt == 0 {
                return Err(XtimError::xdem_file(
                    ln,
                    format!("empty {} field", AXIS_FIELDS[cur as usize]),
                ));
            }
            Ok(())
        };

        for t in 1..self.tok.len() {
            let k = self.tok[t];
            if let Some(kw) = AXIS_FIELDS.iter().position(|&f| f == k) {
                let kw = kw as i32;
                check_close(cur, cnt)?;
                if kw < next {
                    return Err(XtimError::xdem_file(
                        ln,
                        format!(
                            "{} field out of order (the fields are sign, img, gauge, hidden, each at most once)",
                            AXIS_FIELDS[kw as usize]
                        ),
                    ));
                }
                cur = kw;
                next = kw + 1;
                cnt = 0;
                prev = -1;
                continue;
            }
            if cur < 0 {
                return Err(XtimError::xdem_file(ln, format!("unknown axis field '{k}'")));
            }
            if cur == 0 {
                if k != "-" || cnt != 0 {
                    return Err(XtimError::xdem_file(ln, "sign takes only '-'"));
                }
                ax.b = 1;
                cnt += 1;
                continue;
            }
            let col: i64 = if cur == 1 {
                let b0 = k.as_bytes().first().copied().unwrap_or(0);
                let j = if k.len() > 1 && (b0 == b'D' || b0 == b'L') {
                    self.int_token(&k[1..], ln, "img index", k)?
                } else {
                    None
                };
                let Some(j) = j else {
                    return Err(XtimError::xdem_file(ln, format!("img token '{k}'")));
                };
                if b0 == b'D' {
                    if j + self.shift >= self.f.d as i64 {
                        return Err(XtimError::xdem_file(
                            ln,
                            format!(
                                "undeclared detector D{} (header: {} detectors)",
                                j + self.shift,
                                self.f.d
                            ),
                        ));
                    }
                    j + self.shift
                } else {
                    if j >= self.f.o as i64 {
                        return Err(XtimError::xdem_file(
                            ln,
                            format!(
                                "undeclared observable L{j} (header: {} observables)",
                                self.f.o
                            ),
                        ));
                    }
                    self.f.d as i64 + j
                }
            } else {
                let want = if cur == 2 { b'g' } else { b'h' };
                let q = if k.len() > 1 && k.as_bytes()[0] == want {
                    self.int_token(&k[1..], ln, AXIS_FIELDS[cur as usize], k)?
                } else {
                    None
                };
                let Some(q) = q else {
                    return Err(XtimError::xdem_file(
                        ln,
                        format!("{} token '{k}'", AXIS_FIELDS[cur as usize]),
                    ));
                };
                if cur == 2 && q >= self.f.r as i64 {
                    return Err(XtimError::xdem_file(
                        ln,
                        format!("gauge qubit {k} out of range (header: gauge {})", self.f.r),
                    ));
                }
                if cur == 3 && q >= self.f.m as i64 {
                    return Err(XtimError::xdem_file(
                        ln,
                        format!(
                            "hidden-syndrome qubit {k} out of range (header: hidden {})",
                            self.f.m
                        ),
                    ));
                }
                q
            };
            if col == prev {
                return Err(XtimError::xdem_file(
                    ln,
                    format!("duplicate {k} in {} field", AXIS_FIELDS[cur as usize]),
                ));
            }
            if col < prev {
                return Err(XtimError::xdem_file(
                    ln,
                    format!("unsorted {} field", AXIS_FIELDS[cur as usize]),
                ));
            }
            prev = col;
            cnt += 1;
            if cur == 1 {
                set_bit(&mut ax.img.w, col as usize);
            } else if cur == 2 {
                set_bit(&mut ax.k, col as usize);
            } else {
                ax.hidden.push(col as i32);
            }
        }
        check_close(cur, cnt)?;
        if !any_word(&ax.img.w) && !any_word(&ax.k) && ax.hidden.is_empty() {
            return Err(XtimError::xdem_file(ln, format!("axis Q{a} has no qubit")));
        }
        self.f.axes.push(ax);
        self.axis_line.push(ln);
        Ok(())
    }

    fn error(&mut self, it: &Item<'a>, h: &Head<'a>) -> Result<()> {
        let ln = it.lineno;
        if h.has_tag && self.ext {
            return Err(XtimError::xdem_file(ln, "tags are not part of xdem 1"));
        }
        if !h.has_args {
            return Err(XtimError::xdem_file(
                ln,
                "error instruction needs exactly one probability",
            ));
        }
        let p = if let Some(cached) = self.prob_cache.get(h.args) {
            cached
        } else {
            if !stim_args(h.args, &mut self.args) || self.args.len() != 1 {
                return Err(XtimError::xdem_file(
                    ln,
                    format!(
                        "bad error probability '{}' (error instruction needs exactly one probability)",
                        h.args
                    ),
                ));
            }
            let pv = self.args[0];
            if !(0.0..=1.0).contains(&pv) {
                let trimmed = h.args.trim_matches(|c| c == ' ' || c == '\t');
                return Err(XtimError::xdem_file(
                    ln,
                    format!("error probability {trimmed} outside [0, 1]"),
                ));
            }
            self.prob_cache.put(h.args, pv);
            pv
        };
        split_ws(h.rest, &mut self.tok);
        let mut nt = 0;
        while nt < self.tok.len() && !matches!(self.tok[nt], "x" | "rot" | "late") {
            nt += 1;
        }
        if nt < self.tok.len() {
            if !self.ext {
                return Err(XtimError::xdem_file(
                    ln,
                    "x/rot/late field in a file with no xdem header",
                ));
            }
            if h.name != "error" {
                return Err(XtimError::xdem_file(
                    ln,
                    format!("instruction '{}' (xdem spells it 'error')", h.name),
                ));
            }
            Self::canonical_spacing(it)?;
        }
        self.tgt.clear();
        for t in 0..nt {
            let k = self.tok[t];
            if k == "^" {
                if t == 0 || t + 1 == nt {
                    return Err(XtimError::xdem_file(
                        ln,
                        "a separator (^) is the first or last target of the error instruction",
                    ));
                }
                if self.tok[t - 1] == "^" {
                    return Err(XtimError::xdem_file(
                        ln,
                        "adjacent separators (^ ^) in the error instruction",
                    ));
                }
                continue;
            }
            let pre = dl_prefix(k);
            let j = if k.len() > 1 && pre.is_some() {
                self.int_token(&k[1..], ln, "target", k)?
            } else {
                None
            };
            let (Some(pre), Some(j)) = (pre, j) else {
                return Err(XtimError::xdem_file(ln, format!("bad error target '{k}'")));
            };
            if pre == b'D' {
                let d = j + self.shift;
                if self.ext && d >= self.f.d as i64 {
                    return Err(XtimError::xdem_file(
                        ln,
                        format!(
                            "undeclared detector D{d} (header: {} detectors)",
                            self.f.d
                        ),
                    ));
                }
                if d > self.max_det {
                    self.max_det = d;
                    self.max_line = ln;
                }
                self.tgt.push(d);
            } else {
                if self.ext && j >= self.f.o as i64 {
                    return Err(XtimError::xdem_file(
                        ln,
                        format!(
                            "undeclared observable L{j} (header: {} observables)",
                            self.f.o
                        ),
                    ));
                }
                if j > self.max_obs {
                    self.max_obs = j;
                    self.max_line = ln;
                }
                self.tgt.push(OBS_TAG + j);
            }
        }
        if self.ext {
            let d_i64 = self.f.d as i64;
            let asc = self.tgt.windows(2).all(|w| w[1] > w[0]);
            if asc {
                for &x in &self.tgt {
                    self.f.flip_cols.push(if x >= OBS_TAG {
                        (d_i64 + (x - OBS_TAG)) as i32
                    } else {
                        x as i32
                    });
                }
            } else {
                self.tgt.sort_unstable();
                let mut i = 0;
                while i < self.tgt.len() {
                    let mut j = i;
                    while j < self.tgt.len() && self.tgt[j] == self.tgt[i] {
                        j += 1;
                    }
                    if ((j - i) & 1) != 0 {
                        let x = self.tgt[i];
                        self.f.flip_cols.push(if x >= OBS_TAG {
                            (d_i64 + (x - OBS_TAG)) as i32
                        } else {
                            x as i32
                        });
                    }
                    i = j;
                }
            }
            self.f.flip_off.push(self.f.flip_cols.len() as u64);
        } else {
            let asc = self.tgt.windows(2).all(|w| w[1] > w[0]);
            if asc {
                self.pend.extend_from_slice(&self.tgt);
            } else {
                self.tgt.sort_unstable();
                let mut i = 0;
                while i < self.tgt.len() {
                    let mut j = i;
                    while j < self.tgt.len() && self.tgt[j] == self.tgt[i] {
                        j += 1;
                    }
                    if ((j - i) & 1) != 0 {
                        self.pend.push(self.tgt[i]);
                    }
                    i = j;
                }
            }
            self.pend_off.push(self.pend.len() as u64);
        }

        let mut cur: i32 = -1;
        let mut next: i32 = 0;
        let mut cnt = 0usize;
        let mut prev: i64 = -1;
        let num_axes = self.f.axes.len() as i64;
        let check_close = |cur: i32, cnt: usize| -> Result<()> {
            if cur >= 0 && cnt == 0 {
                return Err(XtimError::xdem_file(
                    ln,
                    format!("empty {} field", LINE_FIELDS[cur as usize]),
                ));
            }
            Ok(())
        };
        for t in nt..self.tok.len() {
            let k = self.tok[t];
            if let Some(kw) = LINE_FIELDS.iter().position(|&f| f == k) {
                let kw = kw as i32;
                check_close(cur, cnt)?;
                if kw < next {
                    return Err(XtimError::xdem_file(
                        ln,
                        format!(
                            "{} field out of order (the fields are x, rot, late, each at most once)",
                            LINE_FIELDS[kw as usize]
                        ),
                    ));
                }
                cur = kw;
                next = kw + 1;
                cnt = 0;
                prev = -1;
                continue;
            }
            let (a, e) = if cur == 0 {
                let a = if k.len() > 1 && k.as_bytes()[0] == b'Q' {
                    self.int_token(&k[1..], ln, "axis id", k)?
                } else {
                    None
                };
                let Some(a) = a else {
                    return Err(XtimError::xdem_file(ln, format!("x token '{k}'")));
                };
                (a, 0u8)
            } else {
                let kb = k.as_bytes();
                let a = if kb.len() > 2 && (kb[0] == b'+' || kb[0] == b'-') && kb[1] == b'Q' {
                    self.int_token(&k[2..], ln, "axis id", k)?
                } else {
                    None
                };
                let Some(a) = a else {
                    return Err(XtimError::xdem_file(
                        ln,
                        format!("{} token '{k}'", LINE_FIELDS[cur as usize]),
                    ));
                };
                (a, if kb[0] == b'+' { 1u8 } else { 3u8 })
            };
            if a >= num_axes {
                return Err(XtimError::xdem_file(ln, format!("undeclared axis Q{a}")));
            }
            if a == prev {
                return Err(XtimError::xdem_file(
                    ln,
                    format!("axis Q{a} repeated in {}", LINE_FIELDS[cur as usize]),
                ));
            }
            if a < prev {
                return Err(XtimError::xdem_file(
                    ln,
                    format!("unsorted {} field", LINE_FIELDS[cur as usize]),
                ));
            }
            prev = a;
            cnt += 1;
            if cur == 0 {
                self.f.tau_ax.push(a as i32);
            } else if cur == 1 {
                self.f.rot.push(Rot { axis: a as i32, e });
            } else {
                self.f.late.push(Rot { axis: a as i32, e });
            }
        }
        check_close(cur, cnt)?;
        self.f.p.push(p);
        self.f.src_line.push(ln as i32);
        self.f.tau_off.push(self.f.tau_ax.len() as u64);
        self.f.rot_off.push(self.f.rot.len() as u64);
        self.f.late_off.push(self.f.late.len() as u64);
        self.seen_error = true;
        Ok(())
    }

    fn handle(&mut self, idx: usize) -> Result<()> {
        let it = Item {
            lineno: self.items[idx].lineno,
            body: self.items[idx].body,
        };
        let ln = it.lineno;
        let Some(h) = parse_head(it.body) else {
            return Err(XtimError::xdem_file(
                ln,
                format!("unparseable line '{}'", it.body),
            ));
        };
        if h.name == "xdem" {
            return Err(XtimError::xdem_file(
                ln,
                "an xdem header is only valid as the first line",
            ));
        }
        if h.name.eq_ignore_ascii_case("error") {
            return self.error(&it, &h);
        }
        if h.name.eq_ignore_ascii_case("axis") {
            if h.name != "axis" {
                return Err(XtimError::xdem_file(
                    ln,
                    format!("instruction '{}' (xdem spells it 'axis')", h.name),
                ));
            }
            return self.axis(&it, &h);
        }
        if h.has_tag && self.ext {
            return Err(XtimError::xdem_file(ln, "tags are not part of xdem 1"));
        }
        split_ws(h.rest, &mut self.tok);
        if h.has_args && !stim_args(h.args, &mut self.args) {
            return Err(XtimError::xdem_file(
                ln,
                format!("bad argument '{}' (not a real number)", h.args),
            ));
        }
        if h.name.eq_ignore_ascii_case("detector") {
            if self.tok.len() != 1 {
                return Err(XtimError::xdem_file(
                    ln,
                    format!("detector takes exactly 1 target, got {}", self.tok.len()),
                ));
            }
            let k = self.tok[0];
            let j = if k.len() > 1 && dl_prefix(k) == Some(b'D') {
                self.int_token(&k[1..], ln, "detector", k)?
            } else {
                None
            };
            let Some(j) = j else {
                return Err(XtimError::xdem_file(ln, format!("bad detector target '{k}'")));
            };
            let d = j + self.shift;
            if self.ext && d >= self.f.d as i64 {
                return Err(XtimError::xdem_file(
                    ln,
                    format!("declares detector D{d} (header: {} detectors)", self.f.d),
                ));
            }
            if d > self.max_det {
                self.max_det = d;
                self.max_line = ln;
            }
        } else if h.name.eq_ignore_ascii_case("logical_observable") {
            if h.has_args {
                return Err(XtimError::xdem_file(
                    ln,
                    "logical_observable takes no arguments",
                ));
            }
            if self.tok.len() != 1 {
                return Err(XtimError::xdem_file(
                    ln,
                    format!(
                        "logical_observable takes exactly 1 target, got {}",
                        self.tok.len()
                    ),
                ));
            }
            let k = self.tok[0];
            let j = if k.len() > 1 && dl_prefix(k) == Some(b'L') {
                self.int_token(&k[1..], ln, "observable", k)?
            } else {
                None
            };
            let Some(j) = j else {
                return Err(XtimError::xdem_file(
                    ln,
                    format!("bad logical_observable target '{k}'"),
                ));
            };
            if self.ext && j >= self.f.o as i64 {
                return Err(XtimError::xdem_file(
                    ln,
                    format!("declares observable L{j} (header: {} observables)", self.f.o),
                ));
            }
            if j > self.max_obs {
                self.max_obs = j;
                self.max_line = ln;
            }
        } else if h.name.eq_ignore_ascii_case("shift_detectors") {
            if self.tok.len() != 1 {
                return Err(XtimError::xdem_file(
                    ln,
                    "shift_detectors needs exactly one target",
                ));
            }
            let t0 = self.tok[0];
            let Some(k) = self.int_token(t0, ln, "shift_detectors target", t0)? else {
                return Err(XtimError::xdem_file(
                    ln,
                    format!("bad shift_detectors target '{t0}'"),
                ));
            };
            self.shift = (self.shift + k).min(SHIFT_SAT);
        } else {
            return Err(XtimError::xdem_file(
                ln,
                format!("unknown instruction '{}'", h.name),
            ));
        }
        Ok(())
    }

    fn walk(&mut self, b: usize, e: usize, count: &[i64], close: &[usize]) -> Result<()> {
        let mut steps = 0usize;
        self.walk_bounded(b, e, count, close, 0, &mut steps)
    }

    fn walk_bounded(
        &mut self,
        b: usize,
        e: usize,
        count: &[i64],
        close: &[usize],
        depth: usize,
        steps: &mut usize,
    ) -> Result<()> {
        const MAX_DEPTH: usize = 64;
        const MAX_STEPS: usize = 10_000_000;
        if depth > MAX_DEPTH {
            return Err(XtimError::Capacity(format!(
                "xdem: repeat nesting depth exceeds cap {MAX_DEPTH}"
            )));
        }
        let mut i = b;
        while i < e {
            *steps += 1;
            if *steps > MAX_STEPS {
                return Err(XtimError::Capacity(format!(
                    "xdem: repeat expansion exceeds cap {MAX_STEPS}"
                )));
            }
            if count[i] == -1 {
                self.handle(i)?;
            } else if count[i] >= 0 {
                let c = count[i];
                if close[i] == i + 1 {
                    // Empty repeat body: no-op regardless of repeat count.
                } else {
                    for _ in 0..c {
                        self.walk_bounded(i + 1, close[i], count, close, depth + 1, steps)?;
                    }
                }
                i = close[i];
            }
            i += 1;
        }
        Ok(())
    }

    fn check_header_rank(&self) -> Result<()> {
        let a_cnt = self.f.axes.len();
        let rw = words_for(self.f.r);
        let nw = words_for(self.f.d + self.f.o);
        // Fast pass without carrying `aw` combination words; only reconstruct axis list on error.
        let mut elim = Elim::new(rw * 64, rw, nw, 0);
        let mut v = vec![0u64; elim.tw];
        let mut fail_a = None;
        for a in 0..a_cnt {
            v.fill(0);
            v[..rw].copy_from_slice(&self.f.axes[a].k);
            v[rw..rw + nw].copy_from_slice(&self.f.axes[a].img.w);
            if elim.reduce_or_insert(&mut v) && any_word(&v[rw..rw + nw]) {
                fail_a = Some(a);
                break;
            }
        }
        if let Some(bad_a) = fail_a {
            let aw = words_for(a_cnt);
            let mut elim2 = Elim::new(rw * 64, rw, nw, aw);
            let mut v2 = vec![0u64; elim2.tw];
            for a in 0..=bad_a {
                v2.fill(0);
                v2[..rw].copy_from_slice(&self.f.axes[a].k);
                v2[rw..rw + nw].copy_from_slice(&self.f.axes[a].img.w);
                set_bit(&mut v2, (rw + nw) * 64 + a);
                if elim2.reduce_or_insert(&mut v2) && any_word(&v2[rw..rw + nw]) {
                    return Err(XtimError::xdem_file(
                        self.axis_line[a],
                        format!(
                            "header: rank[img | kappa] != rank kappa (axes {}: kappa sums to 0, img does not)",
                            axis_list(&v2[rw + nw..rw + nw + aw])
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    fn check_operators(&self) -> Result<()> {
        let a_cnt = self.f.axes.len();
        let rw = words_for(self.f.r);
        let mw = words_for(self.f.m);
        let aw = words_for(a_cnt);
        let mut elim = Elim::new((rw + mw) * 64, rw + mw, 0, aw);
        let mut v = vec![0u64; elim.tw];
        let mut ker = Vec::<u64>::new();
        let mut nk = 0usize;
        for a in 0..a_cnt {
            v.fill(0);
            v[..rw].copy_from_slice(&self.f.axes[a].k);
            for &hq in &self.f.axes[a].hidden {
                set_bit(&mut v, rw * 64 + hq as usize);
            }
            set_bit(&mut v, (rw + mw) * 64 + a);
            if elim.reduce_or_insert(&mut v) {
                ker.extend_from_slice(&v[rw + mw..rw + mw + aw]);
                nk += 1;
            }
        }
        if nk == 0 {
            return Ok(());
        }
        let kw = words_for(nk);
        let mut member = vec![0u64; a_cnt * kw];
        for j in 0..nk {
            for w in 0..aw {
                let mut x = ker[j * aw + w];
                while x != 0 {
                    let a = w * 64 + x.trailing_zeros() as usize;
                    x &= x - 1;
                    set_bit(&mut member[a * kw..(a + 1) * kw], j);
                }
            }
        }
        let mut acc = vec![0u64; kw];
        const OK_TAU_MASK: usize = 4095;
        let mut ok_tau_slots: Vec<(usize, usize)> = vec![(0, 0); OK_TAU_MASK + 1];
        for i in 0..self.f.num_lines() {
            let t0 = self.f.tau_off[i] as usize;
            let t1 = self.f.tau_off[i + 1] as usize;
            if t0 == t1 {
                continue;
            }
            let tau = &self.f.tau_ax[t0..t1];
            let mut h = tau.len() as u64 ^ 0x243F_6A88_85A3_08D3;
            for &ax in tau {
                h = (h ^ (ax as u64)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            }
            h ^= h >> 29;
            let slot = (h as usize) & OK_TAU_MASK;
            let (ct0, ct1) = ok_tau_slots[slot];
            if ct1 > ct0 && &self.f.tau_ax[ct0..ct1] == tau {
                continue;
            }
            if let Some(j) = check_op_member_xor(tau, &member, kw, &mut acc) {
                return Err(XtimError::xdem_file(
                    self.f.src_line[i] as usize,
                    format!(
                        "x field is not an operator (it anticommutes with an odd number of the axes {}, whose gauge and hidden-syndrome parts sum to 0)",
                        axis_list(&ker[j * aw..(j + 1) * aw])
                    ),
                ));
            }
            ok_tau_slots[slot] = (t0, t1);
        }
        Ok(())
    }

    fn run(mut self) -> Result<XdemFile> {
        self.split_lines();
        let mut first = 0usize;
        if !self.items.is_empty() {
            let b = self.items[0].body;
            let e = b.bytes().position(is_ws).unwrap_or(b.len());
            if &b[..e] == "xdem" {
                self.ext = true;
                self.f.extended = true;
                let it0 = Item {
                    lineno: self.items[0].lineno,
                    body: self.items[0].body,
                };
                self.header(&it0)?;
                first = 1;
            }
        }
        if !self.ext {
            self.recognize_v1()?;
        }
        self.f.flip_off = vec![0];
        self.f.tau_off = vec![0];
        self.f.rot_off = vec![0];
        self.f.late_off = vec![0];

        let n = self.items.len();
        if !self.has_braces {
            for i in first..n {
                self.handle(i)?;
            }
        } else {
            let mut count = vec![-1i64; n];
            let mut close = vec![0usize; n];
            let mut open = Vec::<usize>::new();
            for i in first..n {
                let ln = self.items[i].lineno;
                let t = self.items[i].body.trim_end_matches(|c| c == ' ' || c == '\t');
                if t == "}" {
                    let Some(op) = open.pop() else {
                        return Err(XtimError::xdem_file(ln, "'}' closes no repeat block"));
                    };
                    close[op] = i;
                    count[i] = -2;
                    continue;
                }
                if !t.ends_with('{') {
                    if t.contains('{') || t.contains('}') {
                        return Err(XtimError::xdem_file(
                            ln,
                            "bad repeat block line (stim writes `repeat N {` and `}` on lines of their own)",
                        ));
                    }
                    continue;
                }
                let Some(h) = parse_head(&t[..t.len() - 1]) else {
                    return Err(XtimError::xdem_file(
                        ln,
                        format!("bad repeat block header '{t}'"),
                    ));
                };
                if !h.name.eq_ignore_ascii_case("repeat") || h.has_args {
                    return Err(XtimError::xdem_file(
                        ln,
                        format!("bad repeat block header '{t}'"),
                    ));
                }
                if h.has_tag && self.ext {
                    return Err(XtimError::xdem_file(ln, "tags are not part of xdem 1"));
                }
                split_ws(h.rest, &mut self.tok);
                let rep = if self.tok.len() == 1 {
                    self.int_token(self.tok[0], ln, "repeat count", self.tok[0])?
                } else {
                    None
                };
                let Some(rep) = rep else {
                    return Err(XtimError::xdem_file(
                        ln,
                        format!("bad repeat block header '{t}'"),
                    ));
                };
                count[i] = rep;
                open.push(i);
            }
            if let Some(&op) = open.last() {
                return Err(XtimError::xdem_file(
                    self.items[op].lineno,
                    "repeat block not closed",
                ));
            }
            self.walk(first, n, &count, &close)?;
        }

        let l = self.f.p.len();
        if self.ext {
            if self.f.tc > l {
                return Err(XtimError::xdem_file(
                    self.header_line,
                    format!("tc {} out of range (the file has {l} error lines)", self.f.tc),
                ));
            }
        } else {
            let d = self.max_det + 1;
            let o = self.max_obs + 1;
            if d + o > MAX_COLUMNS {
                return Err(XtimError::xdem_file(
                    self.max_line,
                    format!("{} readout columns exceed 2^31 - 1", d + o),
                ));
            }
            self.f.d = d as usize;
            self.f.o = o as usize;
            self.f.r = 0;
            self.f.m = 0;
            self.f.tc = l;
            self.f.flip_off = std::mem::take(&mut self.pend_off);
            self.f.flip_cols = std::mem::take(&mut self.pend)
                .into_iter()
                .map(|x| {
                    if x >= OBS_TAG {
                        (self.f.d as i64 + (x - OBS_TAG)) as i32
                    } else {
                        x as i32
                    }
                })
                .collect();
        }
        if self.ext && !self.f.axes.is_empty() {
            self.check_header_rank()?;
            self.check_operators()?;
        }
        Ok(self.f)
    }
}

#[inline(always)]
fn parse_u32_canon_bytes(b: &[u8]) -> Option<usize> {
    let len = b.len();
    if len == 0 || (len > 1 && b[0] == b'0') {
        return None;
    }
    let mut v = 0u64;
    for &c in b {
        if !c.is_ascii_digit() {
            return None;
        }
        v = v * 10 + (c - b'0') as u64;
        if v > INT_MAX as u64 {
            return None;
        }
    }
    Some(v as usize)
}

#[inline]
fn parse_prob_strict_bytes(b: &[u8]) -> Option<f64> {
    if b.is_empty() || b.len() > 63 {
        return None;
    }
    for &c in b {
        if !(c.is_ascii_digit() || matches!(c, b'.' | b'e' | b'E' | b'+' | b'-')) {
            return None;
        }
    }
    // SAFETY: all bytes are ASCII.
    let s = unsafe { std::str::from_utf8_unchecked(b) };
    let v = s.parse::<f64>().ok()?;
    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
        return None;
    }
    Some(v)
}

struct FastXdemChunk {
    ok: bool,
    num_raw_lines: i32,
    p: Vec<f64>,
    flip_off: Vec<u64>,
    flip_cols: Vec<i32>,
    tau_off: Vec<u64>,
    tau_ax: Vec<i32>,
    rot_off: Vec<u64>,
    rot: Vec<Rot>,
    late_off: Vec<u64>,
    late: Vec<Rot>,
    src_line: Vec<i32>,
}

fn parse_xdem_v1_chunk(
    bytes: &[u8],
    line_base: i32,
    d: usize,
    o: usize,
    a_cnt: usize,
    op_kw: usize,
    op_member: &[u64],
) -> FastXdemChunk {
    let est_lines = (bytes.len() / 64).max(16);
    let mut out = FastXdemChunk {
        ok: true,
        num_raw_lines: 0,
        p: Vec::with_capacity(est_lines),
        flip_off: {
            let mut v = Vec::with_capacity(est_lines + 1);
            v.push(0);
            v
        },
        flip_cols: Vec::with_capacity(est_lines * 2),
        tau_off: {
            let mut v = Vec::with_capacity(est_lines + 1);
            v.push(0);
            v
        },
        tau_ax: Vec::with_capacity(est_lines),
        rot_off: {
            let mut v = Vec::with_capacity(est_lines + 1);
            v.push(0);
            v
        },
        rot: Vec::with_capacity(est_lines / 4),
        late_off: {
            let mut v = Vec::with_capacity(est_lines + 1);
            v.push(0);
            v
        },
        late: Vec::new(),
        src_line: Vec::with_capacity(est_lines),
    };

    let mut prob_cache = ProbCache::new();
    const OK_TAU_MASK: usize = 4095;
    let mut ok_tau_slots: Vec<(usize, usize)> = if op_kw > 0 {
        vec![(0, 0); OK_TAU_MASK + 1]
    } else {
        Vec::new()
    };
    let mut op_acc: Vec<u64> = if op_kw > 0 {
        vec![0u64; op_kw]
    } else {
        Vec::new()
    };

    let total = bytes.len();
    let mut pos = 0usize;
    let mut rel_line = 0i32;

    while pos < total {
        let start = pos;
        let nl = bytes[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map_or(total, |off| pos + off);
        pos = if nl < total { nl + 1 } else { total };
        let cur_line = line_base + rel_line;
        rel_line += 1;

        let mut end = nl;
        if end > start && bytes[end - 1] == b'\r' {
            end -= 1;
        }
        let mut b = start;
        while b < end && bytes[b] == b' ' {
            b += 1;
        }
        if b == end || bytes[b] == b'#' {
            continue;
        }
        if bytes[b] == b'\t' {
            out.ok = false;
            return out;
        }
        let line = &bytes[b..end];
        if line.len() < 7 || &line[..6] != b"error(" {
            out.ok = false;
            return out;
        }
        let Some(rp_rel) = line[6..].iter().position(|&c| c == b')') else {
            out.ok = false;
            return out;
        };
        let p_bytes = &line[6..6 + rp_rel];
        let p = if let Some(cached) = prob_cache.get_bytes(p_bytes) {
            cached
        } else {
            let Some(pv) = parse_prob_strict_bytes(p_bytes) else {
                out.ok = false;
                return out;
            };
            prob_cache.put_bytes(p_bytes, pv);
            pv
        };

        let flip_start = out.flip_cols.len();
        let tau_start = out.tau_ax.len();
        let rest = &line[7 + rp_rel..];
        let rn = rest.len();
        let mut asc = true;
        let mut prev_tgt = -1i32;

        if rn > 0 {
            if rest[0] != b' ' || rest[rn - 1] == b' ' {
                out.ok = false;
                return out;
            }
            let mut idx = 1usize;
            let mut in_fields = false;
            let mut cur: i32 = -1;
            let mut next_field: i32 = 0;
            let mut cnt = 0usize;
            let mut prev_ax: i64 = -1;

            while idx < rn {
                let t0 = idx;
                while idx < rn && rest[idx] != b' ' {
                    let c = rest[idx];
                    if c == b'\t' || c == b'#' {
                        out.ok = false;
                        return out;
                    }
                    idx += 1;
                }
                if idx == t0 {
                    // Double space violates canonical_spacing.
                    out.ok = false;
                    return out;
                }
                let tok = &rest[t0..idx];
                if idx < rn {
                    idx += 1; // consume single space
                }
                let b0 = tok[0];
                let kw_opt = match b0 {
                    b'x' if tok.len() == 1 => Some(0i32),
                    b'r' if tok == b"rot" => Some(1i32),
                    b'l' if tok == b"late" => Some(2i32),
                    _ => None,
                };
                if !in_fields {
                    if let Some(kw) = kw_opt {
                        in_fields = true;
                        cur = kw;
                        next_field = kw + 1;
                        cnt = 0;
                        prev_ax = -1;
                        continue;
                    }
                    if tok.len() < 2 {
                        out.ok = false;
                        return out;
                    }
                    let col = match b0 {
                        b'D' | b'd' => {
                            let Some(j) = parse_u32_canon_bytes(&tok[1..]) else {
                                out.ok = false;
                                return out;
                            };
                            if j >= d {
                                out.ok = false;
                                return out;
                            }
                            j as i32
                        }
                        b'L' | b'l' => {
                            let Some(j) = parse_u32_canon_bytes(&tok[1..]) else {
                                out.ok = false;
                                return out;
                            };
                            if j >= o {
                                out.ok = false;
                                return out;
                            }
                            (d + j) as i32
                        }
                        _ => {
                            out.ok = false;
                            return out;
                        }
                    };
                    if col <= prev_tgt {
                        asc = false;
                    }
                    prev_tgt = col;
                    out.flip_cols.push(col);
                    continue;
                }

                if let Some(kw) = kw_opt {
                    if cur >= 0 && cnt == 0 {
                        out.ok = false;
                        return out;
                    }
                    if kw < next_field {
                        out.ok = false;
                        return out;
                    }
                    cur = kw;
                    next_field = kw + 1;
                    cnt = 0;
                    prev_ax = -1;
                    continue;
                }

                if cur == 0 {
                    if tok.len() < 2 || b0 != b'Q' {
                        out.ok = false;
                        return out;
                    }
                    let Some(a) = parse_u32_canon_bytes(&tok[1..]) else {
                        out.ok = false;
                        return out;
                    };
                    if a >= a_cnt || a as i64 <= prev_ax {
                        out.ok = false;
                        return out;
                    }
                    prev_ax = a as i64;
                    cnt += 1;
                    out.tau_ax.push(a as i32);
                } else {
                    if tok.len() < 3 || (b0 != b'+' && b0 != b'-') || tok[1] != b'Q' {
                        out.ok = false;
                        return out;
                    }
                    let Some(a) = parse_u32_canon_bytes(&tok[2..]) else {
                        out.ok = false;
                        return out;
                    };
                    if a >= a_cnt || a as i64 <= prev_ax {
                        out.ok = false;
                        return out;
                    }
                    prev_ax = a as i64;
                    cnt += 1;
                    let r = Rot {
                        axis: a as i32,
                        e: if b0 == b'+' { 1u8 } else { 3u8 },
                    };
                    if cur == 1 {
                        out.rot.push(r);
                    } else {
                        out.late.push(r);
                    }
                }
            }
            if in_fields && cur >= 0 && cnt == 0 {
                out.ok = false;
                return out;
            }
        }

        if !asc {
            let sl = &mut out.flip_cols[flip_start..];
            sl.sort_unstable();
            let mut w = 0usize;
            let mut i = 0usize;
            while i < sl.len() {
                let mut j = i + 1;
                while j < sl.len() && sl[j] == sl[i] {
                    j += 1;
                }
                if ((j - i) & 1) != 0 {
                    sl[w] = sl[i];
                    w += 1;
                }
                i = j;
            }
            out.flip_cols.truncate(flip_start + w);
        }

        if op_kw > 0 && out.tau_ax.len() > tau_start {
            let tau = &out.tau_ax[tau_start..];
            let mut h = tau.len() as u64 ^ 0x243F_6A88_85A3_08D3;
            for &ax in tau {
                h = (h ^ (ax as u64)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            }
            h ^= h >> 29;
            let slot = (h as usize) & OK_TAU_MASK;
            let (ct0, ct1) = ok_tau_slots[slot];
            if !(ct1 > ct0 && &out.tau_ax[ct0..ct1] == tau) {
                if check_op_member_xor(tau, op_member, op_kw, &mut op_acc).is_some() {
                    out.ok = false;
                    return out;
                }
                ok_tau_slots[slot] = (tau_start, out.tau_ax.len());
            }
        }

        out.p.push(p);
        out.src_line.push(cur_line);
        out.flip_off.push(out.flip_cols.len() as u64);
        out.tau_off.push(out.tau_ax.len() as u64);
        out.rot_off.push(out.rot.len() as u64);
        out.late_off.push(out.late.len() as u64);
    }

    out.num_raw_lines = rel_line;
    out
}

/// Zero-copy single-pass (and parallel chunked for bodies >= 256 KiB) parser for canonical `.xdem` v1 files.
/// Returns `Ok(None)` on any non-standard construct or error so `parse()` falls back to `Reader` for
/// 100% identical error messages and conventional Stim DEM / `repeat` handling.
fn try_parse_xdem_v1_fast(text: &str) -> Result<Option<XdemFile>> {
    let bytes = text.as_bytes();
    let mut cursor = std::io::Cursor::new(bytes);
    let Some(hdr) = parse_xdem_v1_header(&mut cursor)? else {
        return Ok(None);
    };

    if hdr.first_body_line.is_empty() {
        if hdr.tc > 0 {
            return Ok(None);
        }
        return Ok(Some(XdemFile {
            extended: true,
            d: hdr.d,
            o: hdr.o,
            r: hdr.r,
            m: hdr.m,
            tc: hdr.tc,
            axes: hdr.axes,
            p: Vec::new(),
            flip_off: vec![0],
            flip_cols: Vec::new(),
            tau_off: vec![0],
            tau_ax: Vec::new(),
            rot_off: vec![0],
            rot: Vec::new(),
            late_off: vec![0],
            late: Vec::new(),
            src_line: Vec::new(),
        }));
    }

    let body_start = (cursor.position() as usize) - hdr.first_body_line.len();
    let body = &bytes[body_start..];
    let a_cnt = hdr.axes.len();

    const PAR_THRESHOLD: usize = 256 * 1024;
    let n_chunks = if body.len() >= PAR_THRESHOLD {
        let avail = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 8);
        avail.min((body.len() / (64 * 1024)).max(1))
    } else {
        1
    };

    let mut slices: Vec<&[u8]> = Vec::with_capacity(n_chunks);
    if n_chunks <= 1 {
        slices.push(body);
    } else {
        let mut cur = 0usize;
        for c in 0..n_chunks {
            if cur >= body.len() {
                break;
            }
            let end = if c + 1 == n_chunks {
                body.len()
            } else {
                let target = (c + 1) * body.len() / n_chunks;
                if target <= cur {
                    cur
                } else {
                    match body[target..].iter().position(|&b| b == b'\n') {
                        Some(off) => target + off + 1,
                        None => body.len(),
                    }
                }
            };
            if end > cur {
                slices.push(&body[cur..end]);
                cur = end;
            }
        }
    }

    if slices.len() == 1 {
        let ch = parse_xdem_v1_chunk(
            slices[0],
            hdr.first_body_lineno as i32,
            hdr.d,
            hdr.o,
            a_cnt,
            hdr.op_kw,
            &hdr.op_member,
        );
        if !ch.ok || hdr.tc > ch.p.len() {
            return Ok(None);
        }
        return Ok(Some(XdemFile {
            extended: true,
            d: hdr.d,
            o: hdr.o,
            r: hdr.r,
            m: hdr.m,
            tc: hdr.tc,
            axes: hdr.axes,
            p: ch.p,
            flip_off: ch.flip_off,
            flip_cols: ch.flip_cols,
            tau_off: ch.tau_off,
            tau_ax: ch.tau_ax,
            rot_off: ch.rot_off,
            rot: ch.rot,
            late_off: ch.late_off,
            late: ch.late,
            src_line: ch.src_line,
        }));
    }

    let op_mem_ref = hdr.op_member.as_slice();
    let d = hdr.d;
    let o = hdr.o;
    let op_kw = hdr.op_kw;
    let chunks: Vec<FastXdemChunk> = std::thread::scope(|sc| {
        let mut handles = Vec::with_capacity(slices.len() - 1);
        for &sl in &slices[1..] {
            handles.push(sc.spawn(move || {
                parse_xdem_v1_chunk(sl, 0, d, o, a_cnt, op_kw, op_mem_ref)
            }));
        }
        let mut out = Vec::with_capacity(slices.len());
        out.push(parse_xdem_v1_chunk(
            slices[0],
            0,
            d,
            o,
            a_cnt,
            op_kw,
            op_mem_ref,
        ));
        for h in handles {
            out.push(h.join().unwrap());
        }
        out
    });

    let mut total_lines = 0usize;
    let mut total_flips = 0usize;
    let mut total_tau = 0usize;
    let mut total_rot = 0usize;
    let mut total_late = 0usize;
    for c in &chunks {
        if !c.ok {
            return Ok(None);
        }
        total_lines += c.p.len();
        total_flips += c.flip_cols.len();
        total_tau += c.tau_ax.len();
        total_rot += c.rot.len();
        total_late += c.late.len();
    }
    if hdr.tc > total_lines {
        return Ok(None);
    }

    let mut p = Vec::with_capacity(total_lines);
    let mut flip_off = Vec::with_capacity(total_lines + 1);
    let mut flip_cols = Vec::with_capacity(total_flips);
    let mut tau_off = Vec::with_capacity(total_lines + 1);
    let mut tau_ax = Vec::with_capacity(total_tau);
    let mut rot_off = Vec::with_capacity(total_lines + 1);
    let mut rot = Vec::with_capacity(total_rot);
    let mut late_off = Vec::with_capacity(total_lines + 1);
    let mut late = Vec::with_capacity(total_late);
    let mut src_line = Vec::with_capacity(total_lines);

    flip_off.push(0);
    tau_off.push(0);
    rot_off.push(0);
    late_off.push(0);

    let mut line_base = hdr.first_body_lineno as i32;
    let mut f_base = 0u64;
    let mut t_base = 0u64;
    let mut r_base = 0u64;
    let mut l_base = 0u64;

    for c in chunks {
        p.extend_from_slice(&c.p);
        flip_cols.extend_from_slice(&c.flip_cols);
        tau_ax.extend_from_slice(&c.tau_ax);
        rot.extend_from_slice(&c.rot);
        late.extend_from_slice(&c.late);
        for &off in &c.flip_off[1..] {
            flip_off.push(f_base + off);
        }
        for &off in &c.tau_off[1..] {
            tau_off.push(t_base + off);
        }
        for &off in &c.rot_off[1..] {
            rot_off.push(r_base + off);
        }
        for &off in &c.late_off[1..] {
            late_off.push(l_base + off);
        }
        for &rl in &c.src_line {
            src_line.push(line_base + rl);
        }
        f_base = *flip_off.last().unwrap();
        t_base = *tau_off.last().unwrap();
        r_base = *rot_off.last().unwrap();
        l_base = *late_off.last().unwrap();
        line_base += c.num_raw_lines;
    }

    Ok(Some(XdemFile {
        extended: true,
        d: hdr.d,
        o: hdr.o,
        r: hdr.r,
        m: hdr.m,
        tc: hdr.tc,
        axes: hdr.axes,
        p,
        flip_off,
        flip_cols,
        tau_off,
        tau_ax,
        rot_off,
        rot,
        late_off,
        late,
        src_line,
    }))
}

/// Parse an `.xdem` v1 file or conventional Stim DEM text.
pub fn parse(text: &str) -> Result<XdemFile> {
    if let Some(f) = try_parse_xdem_v1_fast(text)? {
        return Ok(f);
    }
    Reader::new(text).run()
}

/// Callback sink for single-pass streaming `.xdem` v1 parsing (avoids holding full file text
/// and intermediate `XdemFile` line arrays in RAM when constructing a sampler-only `XdemSampler`).
pub(crate) trait XdemStreamSink {
    fn on_axes(
        &mut self,
        d: usize,
        o: usize,
        r: usize,
        m: usize,
        tc: usize,
        axes: Vec<Axis>,
    ) -> Result<()>;

    fn on_error(
        &mut self,
        ln: usize,
        p: f64,
        flips: &[i32],
        tau: &[i32],
        rot: &[Rot],
        late: &[Rot],
    ) -> Result<()>;
}

/// Stream-parse an `.xdem` v1 source line-by-line into `sink` without holding the whole file or
/// `XdemFile` line buffers in memory.
///
/// Returns `Ok(true)` if an `.xdem` v1 header was found and streamed, or `Ok(false)` if the first
/// non-empty line is not an `xdem` header (so the caller can fall back to `parse()` for plain DEMs).
/// NEON-accelerated (on little-endian aarch64) XOR check of `tau` axes against `op_member` (rows of `op_kw` u64s).
/// Returns `Some(failing_kernel_idx)` if any kernel parity bit is nonzero, else `None`.
#[inline]
pub(crate) fn check_op_member_xor(
    tau: &[i32],
    op_member: &[u64],
    op_kw: usize,
    op_acc: &mut [u64],
) -> Option<usize> {
    if op_kw == 0 || tau.is_empty() {
        return None;
    }
    op_acc[..op_kw].fill(0);
    let mem_p = op_member.as_ptr();
    let acc_p = op_acc.as_mut_ptr();
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    unsafe {
        use core::arch::aarch64::*;
        let pairs = op_kw >> 1;
        let rem = op_kw & 1;
        for &ax in tau {
            let row = mem_p.add((ax as usize) * op_kw);
            for p in 0..pairs {
                let off = p * 2;
                let a = vld1q_u64(acc_p.add(off));
                let b = vld1q_u64(row.add(off));
                vst1q_u64(acc_p.add(off), veorq_u64(a, b));
            }
            if rem != 0 {
                let off = pairs * 2;
                *acc_p.add(off) ^= *row.add(off);
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        #[target_feature(enable = "avx2")]
        unsafe fn xor_avx2(tau: &[i32], mem_p: *const u64, op_kw: usize, acc_p: *mut u64) {
            use core::arch::x86_64::*;
            let quads = op_kw >> 2;
            let rem = op_kw & 3;
            let q_off = quads * 4;
            for &ax in tau {
                let row = mem_p.add((ax as usize) * op_kw);
                for q in 0..quads {
                    let off = q * 4;
                    let ap = acc_p.add(off) as *mut __m256i;
                    let rp = row.add(off) as *const __m256i;
                    _mm256_storeu_si256(
                        ap,
                        _mm256_xor_si256(_mm256_loadu_si256(ap), _mm256_loadu_si256(rp)),
                    );
                }
                if rem >= 2 {
                    let ap = acc_p.add(q_off) as *mut __m128i;
                    let rp = row.add(q_off) as *const __m128i;
                    _mm_storeu_si128(
                        ap,
                        _mm_xor_si128(_mm_loadu_si128(ap), _mm_loadu_si128(rp)),
                    );
                }
                if (rem & 1) != 0 {
                    let off = op_kw - 1;
                    *acc_p.add(off) ^= *row.add(off);
                }
            }
        }
        let use_avx2 = {
            #[cfg(target_feature = "avx2")]
            {
                true
            }
            #[cfg(not(target_feature = "avx2"))]
            {
                std::arch::is_x86_feature_detected!("avx2")
            }
        };
        if op_kw >= 4 && use_avx2 {
            xor_avx2(tau, mem_p, op_kw, acc_p);
        } else {
            use core::arch::x86_64::*;
            let pairs = op_kw >> 1;
            let rem = op_kw & 1;
            for &ax in tau {
                let row = mem_p.add((ax as usize) * op_kw);
                for p in 0..pairs {
                    let off = p * 2;
                    let ap = acc_p.add(off) as *mut __m128i;
                    let rp = row.add(off) as *const __m128i;
                    _mm_storeu_si128(
                        ap,
                        _mm_xor_si128(_mm_loadu_si128(ap), _mm_loadu_si128(rp)),
                    );
                }
                if rem != 0 {
                    let off = pairs * 2;
                    *acc_p.add(off) ^= *row.add(off);
                }
            }
        }
    }
    #[cfg(not(any(all(target_arch = "aarch64", target_endian = "little"), target_arch = "x86_64")))]
    unsafe {
        for &ax in tau {
            let row = mem_p.add((ax as usize) * op_kw);
            for w in 0..op_kw {
                *acc_p.add(w) ^= *row.add(w);
            }
        }
    }
    for w in 0..op_kw {
        let v = op_acc[w];
        if v != 0 {
            return Some(w * 64 + v.trailing_zeros() as usize);
        }
    }
    None
}

/// Parsed `.xdem` v1 header + finalized axes + operator-check matrix, stopped right at the first non-axis body line.
pub(crate) struct XdemV1Header {
    pub(crate) d: usize,
    pub(crate) o: usize,
    pub(crate) r: usize,
    pub(crate) m: usize,
    pub(crate) tc: usize,
    pub(crate) axes: Vec<Axis>,
    pub(crate) op_kw: usize,
    pub(crate) op_member: Vec<u64>,
    pub(crate) first_body_line: Vec<u8>,
    pub(crate) first_body_lineno: usize,
}

/// Parse only the `xdem 1` header and all `axis` declarations from `reader`, run §3.5 header-rank and operator-kernel
/// setup, and leave `reader` positioned immediately after the first non-blank, non-axis line (returned in
/// `first_body_line`). Returns `Ok(None)` if the stream does not start with an `xdem` header or hits a construct
/// requiring the general streaming / full parser.
pub(crate) fn parse_xdem_v1_header<R: std::io::BufRead>(
    reader: &mut R,
) -> Result<Option<XdemV1Header>> {
    #[inline]
    fn strip_line_hdr(raw: &str) -> &str {
        let bytes = raw.as_bytes();
        let mut e = bytes.len();
        if e > 0 && bytes[e - 1] == b'\n' {
            e -= 1;
        }
        if e > 0 && bytes[e - 1] == b'\r' {
            e -= 1;
        }
        let mut b = 0usize;
        while b < e && is_ws(bytes[b]) {
            b += 1;
        }
        let mut in_tag = false;
        let mut c = e;
        for i in b..e {
            match bytes[i] {
                b'[' => in_tag = true,
                b']' => in_tag = false,
                b'#' if !in_tag => {
                    c = i;
                    break;
                }
                _ => {}
            }
        }
        if c != e {
            while c > b && is_ws(bytes[c - 1]) {
                c -= 1;
            }
        }
        let mut t = c;
        while t > b && is_ws(bytes[t - 1]) {
            t -= 1;
        }
        if t > b {
            &raw[b..c]
        } else {
            ""
        }
    }

    #[inline]
    fn int_canon_hdr(digits: &str, line: usize) -> Result<Option<i64>> {
        let b = digits.as_bytes();
        if b.is_empty() {
            return Ok(None);
        }
        let mut v = 0i64;
        for &ch in b {
            if !ch.is_ascii_digit() {
                return Ok(None);
            }
            v = v * 10 + (ch - b'0') as i64;
            if v > INT_MAX {
                return Err(XtimError::xdem_file(
                    line,
                    format!("non-canonical integer '{digits}'"),
                ));
            }
        }
        if b.len() > 1 && b[0] == b'0' {
            return Err(XtimError::xdem_file(
                line,
                format!("non-canonical integer '{digits}'"),
            ));
        }
        Ok(Some(v))
    }

    let mut line = String::with_capacity(4096);
    let mut lineno = 0usize;
    let (d, o, r, m, tc) = loop {
        line.clear();
        if reader
            .read_line(&mut line)
            .map_err(|e| XtimError::XdemFile(e.to_string()))?
            == 0
        {
            return Ok(None);
        }
        lineno += 1;
        let body = strip_line_hdr(&line);
        if body.is_empty() {
            continue;
        }
        let e = body.bytes().position(is_ws).unwrap_or(body.len());
        if &body[..e] != "xdem" {
            return Ok(None);
        }
        let it = Item { lineno, body };
        Reader::canonical_spacing(&it)?;
        let mut tok = Vec::<&str>::new();
        split_ws(body, &mut tok);
        if tok.len() != 12 {
            return Ok(None);
        }
        let Some(1) = int_canon_hdr(tok[1], lineno)? else {
            return Ok(None);
        };
        let names = ["detectors", "observables", "gauge", "hidden", "tc"];
        let mut val = [0i64; 5];
        for (f, &name) in names.iter().enumerate() {
            if tok[2 + 2 * f] != name {
                return Ok(None);
            }
            let Some(parsed) = int_canon_hdr(tok[3 + 2 * f], lineno)? else {
                return Ok(None);
            };
            val[f] = parsed;
        }
        if val[0] + val[1] > MAX_COLUMNS || val[2] > MAX_COLUMNS || val[3] > MAX_COLUMNS {
            return Ok(None);
        }
        break (
            val[0] as usize,
            val[1] as usize,
            val[2] as usize,
            val[3] as usize,
            val[4] as usize,
        );
    };

    let mut axes = Vec::<Axis>::new();
    let mut axis_line = Vec::<usize>::new();
    let mut first_body_line = Vec::<u8>::new();
    let mut first_body_lineno = 0usize;
    let mut tok_ranges = Vec::<(usize, usize)>::new();

    loop {
        line.clear();
        if reader
            .read_line(&mut line)
            .map_err(|e| XtimError::XdemFile(e.to_string()))?
            == 0
        {
            break;
        }
        lineno += 1;
        let body = strip_line_hdr(&line);
        if body.is_empty() {
            continue;
        }
        let Some(h) = parse_head(body) else {
            return Ok(None);
        };
        if h.name == "axis" {
            let it = Item { lineno, body };
            if Reader::canonical_spacing(&it).is_err() || h.has_tag || h.has_args {
                return Ok(None);
            }
            split_ws_ranges(h.rest, &mut tok_ranges);
            if tok_ranges.is_empty() {
                return Ok(None);
            }
            let (t0a, t0b) = tok_ranges[0];
            let id = &h.rest[t0a..t0b];
            let a = if id.len() > 1 && id.as_bytes()[0] == b'Q' {
                match int_canon_hdr(&id[1..], lineno) {
                    Ok(Some(v)) => v,
                    _ => return Ok(None),
                }
            } else {
                return Ok(None);
            };
            if a as usize != axes.len() {
                return Ok(None);
            }
            let mut ax = Axis {
                img: Bits::zeros(d + o),
                k: vec![0u64; words_for(r)],
                hidden: Vec::new(),
                b: 0,
            };
            let mut cur: i32 = -1;
            let mut next: i32 = 0;
            let mut cnt = 0usize;
            let mut prev: i64 = -1;
            for &(ta, tb) in &tok_ranges[1..] {
                let k = &h.rest[ta..tb];
                if let Some(kw) = AXIS_FIELDS.iter().position(|&f| f == k) {
                    let kw = kw as i32;
                    if cur >= 0 && cnt == 0 {
                        return Ok(None);
                    }
                    if kw < next {
                        return Ok(None);
                    }
                    cur = kw;
                    next = kw + 1;
                    cnt = 0;
                    prev = -1;
                    continue;
                }
                if cur < 0 {
                    return Ok(None);
                }
                if cur == 0 {
                    if k != "-" || cnt > 0 {
                        return Ok(None);
                    }
                    ax.b = 1;
                    cnt = 1;
                    continue;
                }
                let col: i64 = if cur == 1 {
                    let b0 = k.as_bytes().first().copied().unwrap_or(0);
                    let j = if k.len() > 1 && (b0 == b'D' || b0 == b'L') {
                        match int_canon_hdr(&k[1..], lineno) {
                            Ok(Some(v)) => v,
                            _ => return Ok(None),
                        }
                    } else {
                        return Ok(None);
                    };
                    if b0 == b'D' {
                        if j >= d as i64 {
                            return Ok(None);
                        }
                        j
                    } else {
                        if j >= o as i64 {
                            return Ok(None);
                        }
                        d as i64 + j
                    }
                } else {
                    let want = if cur == 2 { b'g' } else { b'h' };
                    let q = if k.len() > 1 && k.as_bytes()[0] == want {
                        match int_canon_hdr(&k[1..], lineno) {
                            Ok(Some(v)) => v,
                            _ => return Ok(None),
                        }
                    } else {
                        return Ok(None);
                    };
                    if cur == 2 && q >= r as i64 {
                        return Ok(None);
                    }
                    if cur == 3 && q >= m as i64 {
                        return Ok(None);
                    }
                    q
                };
                if col <= prev {
                    return Ok(None);
                }
                prev = col;
                cnt += 1;
                if cur == 1 {
                    set_bit(&mut ax.img.w, col as usize);
                } else if cur == 2 {
                    set_bit(&mut ax.k, col as usize);
                } else {
                    ax.hidden.push(col as i32);
                }
            }
            if (cur >= 0 && cnt == 0) || (!any_word(&ax.img.w) && !any_word(&ax.k) && ax.hidden.is_empty()) {
                return Ok(None);
            }
            axes.push(ax);
            axis_line.push(lineno);
            continue;
        }
        first_body_line.extend_from_slice(line.as_bytes());
        first_body_lineno = lineno;
        break;
    }

    let a_cnt = axes.len();
    let mut op_kw = 0usize;
    let mut op_member = Vec::<u64>::new();
    if a_cnt > 0 {
        let rw = words_for(r);
        let nw = words_for(d + o);
        let aw = words_for(a_cnt);
        // Header-only loader returns Ok(None) on failure without formatting axis_list, so skip aw words.
        let mut elim = Elim::new(rw * 64, rw, nw, 0);
        let mut v = vec![0u64; elim.tw];
        for a in 0..a_cnt {
            v.fill(0);
            v[..rw].copy_from_slice(&axes[a].k);
            v[rw..rw + nw].copy_from_slice(&axes[a].img.w);
            if elim.reduce_or_insert(&mut v) && any_word(&v[rw..rw + nw]) {
                return Ok(None);
            }
        }
        let mw = words_for(m);
        let mut elim_op = Elim::new((rw + mw) * 64, rw + mw, 0, aw);
        let mut vo = vec![0u64; elim_op.tw];
        let mut op_ker = Vec::<u64>::new();
        let mut nk = 0usize;
        for a in 0..a_cnt {
            vo.fill(0);
            vo[..rw].copy_from_slice(&axes[a].k);
            for &hq in &axes[a].hidden {
                set_bit(&mut vo, rw * 64 + hq as usize);
            }
            set_bit(&mut vo, (rw + mw) * 64 + a);
            if elim_op.reduce_or_insert(&mut vo) {
                op_ker.extend_from_slice(&vo[rw + mw..rw + mw + aw]);
                nk += 1;
            }
        }
        if nk > 0 {
            let kw = words_for(nk);
            op_kw = kw;
            op_member.resize(a_cnt * kw, 0);
            for j in 0..nk {
                for w in 0..aw {
                    let mut x = op_ker[j * aw + w];
                    while x != 0 {
                        let a = w * 64 + x.trailing_zeros() as usize;
                        x &= x - 1;
                        set_bit(&mut op_member[a * kw..(a + 1) * kw], j);
                    }
                }
            }
        }
    }

    Ok(Some(XdemV1Header {
        d,
        o,
        r,
        m,
        tc,
        axes,
        op_kw,
        op_member,
        first_body_line,
        first_body_lineno,
    }))
}

pub(crate) fn parse_xdem_v1_stream<R: std::io::BufRead, S: XdemStreamSink>(
    mut reader: R,
    sink: &mut S,
) -> Result<bool> {
    #[inline]
    fn strip_line(raw: &str) -> &str {
        let bytes = raw.as_bytes();
        let mut e = bytes.len();
        if e > 0 && bytes[e - 1] == b'\n' {
            e -= 1;
        }
        if e > 0 && bytes[e - 1] == b'\r' {
            e -= 1;
        }
        let mut b = 0usize;
        while b < e && is_ws(bytes[b]) {
            b += 1;
        }
        let mut in_tag = false;
        let mut c = e;
        for i in b..e {
            match bytes[i] {
                b'[' => in_tag = true,
                b']' => in_tag = false,
                b'#' if !in_tag => {
                    c = i;
                    break;
                }
                _ => {}
            }
        }
        if c != e {
            while c > b && is_ws(bytes[c - 1]) {
                c -= 1;
            }
        }
        let mut t = c;
        while t > b && is_ws(bytes[t - 1]) {
            t -= 1;
        }
        if t > b {
            &raw[b..c]
        } else {
            ""
        }
    }

    #[inline]
    fn int_canon(digits: &str, line: usize) -> Result<Option<i64>> {
        let b = digits.as_bytes();
        if b.is_empty() {
            return Ok(None);
        }
        let mut v = 0i64;
        for &ch in b {
            if !ch.is_ascii_digit() {
                return Ok(None);
            }
            v = v * 10 + (ch - b'0') as i64;
            if v > INT_MAX {
                return Err(XtimError::xdem_file(
                    line,
                    format!("non-canonical integer '{digits}'"),
                ));
            }
        }
        if b.len() > 1 && b[0] == b'0' {
            return Err(XtimError::xdem_file(
                line,
                format!("non-canonical integer '{digits}'"),
            ));
        }
        Ok(Some(v))
    }

    let mut line = String::with_capacity(4096);
    let mut lineno = 0usize;
    let mut args = Vec::<f64>::new();

    // Find first non-blank line and verify `xdem` header.
    let (d, o, r, m, tc) = loop {
        line.clear();
        if reader.read_line(&mut line).map_err(|e| XtimError::XdemFile(e.to_string()))? == 0 {
            return Ok(false);
        }
        lineno += 1;
        let body = strip_line(&line);
        if body.is_empty() {
            continue;
        }
        let e = body.bytes().position(is_ws).unwrap_or(body.len());
        if &body[..e] != "xdem" {
            return Ok(false);
        }
        let it = Item { lineno, body };
        Reader::canonical_spacing(&it)?;
        let mut tok = Vec::<&str>::new();
        split_ws(body, &mut tok);
        if tok.len() < 2 {
            return Err(XtimError::xdem_file(
                lineno,
                "header field missing (expected the version after 'xdem')",
            ));
        }
        let Some(v) = int_canon(tok[1], lineno)? else {
            return Err(XtimError::xdem_file(
                lineno,
                format!("unknown xdem version {}", tok[1]),
            ));
        };
        if v != 1 {
            return Err(XtimError::xdem_file(lineno, format!("unknown xdem version {v}")));
        }
        let names = ["detectors", "observables", "gauge", "hidden", "tc"];
        let mut val = [0i64; 5];
        for (f, &name) in names.iter().enumerate() {
            let i = 2 + 2 * f;
            if i >= tok.len() {
                return Err(XtimError::xdem_file(
                    lineno,
                    format!("header field missing (expected '{name}')"),
                ));
            }
            if tok[i] != name {
                return Err(XtimError::xdem_file(
                    lineno,
                    format!("header field '{}' (expected '{name}')", tok[i]),
                ));
            }
            if i + 1 >= tok.len() {
                return Err(XtimError::xdem_file(
                    lineno,
                    format!("header field '{name}' has no value"),
                ));
            }
            let Some(parsed) = int_canon(tok[i + 1], lineno)? else {
                return Err(XtimError::xdem_file(
                    lineno,
                    format!("header field '{name}' has a bad value '{}'", tok[i + 1]),
                ));
            };
            val[f] = parsed;
        }
        if tok.len() > 12 {
            return Err(XtimError::xdem_file(
                lineno,
                format!("header field '{}' (expected the end of the line)", tok[12]),
            ));
        }
        if val[0] + val[1] > MAX_COLUMNS {
            return Err(XtimError::xdem_file(
                lineno,
                format!("{} readout columns exceed 2^31 - 1", val[0] + val[1]),
            ));
        }
        break (
            val[0] as usize,
            val[1] as usize,
            val[2] as usize,
            val[3] as usize,
            val[4] as usize,
        );
    };

    let mut axes = Vec::<Axis>::new();
    let mut axis_line = Vec::<usize>::new();
    let mut axes_finalized = false;
    let mut shift = 0i64;
    let mut seen_error = false;
    // Operator-check tables built once after the last axis line.
    let mut op_kw = 0usize;
    let mut op_aw = 0usize;
    let mut op_ker = Vec::<u64>::new();
    let mut op_member = Vec::<u64>::new();
    let mut op_acc = Vec::<u64>::new();
    let mut num_axes_i64 = 0i64;

    let mut tgt = Vec::<i64>::new();
    let mut flips = Vec::<i32>::new();
    let mut tau = Vec::<i32>::new();
    let mut rot = Vec::<Rot>::new();
    let mut late = Vec::<Rot>::new();
    let mut prob_cache = ProbCache::new();
    let mut tok_ranges = Vec::<(usize, usize)>::new();
    let mut n_err = 0usize;
    let mut header_line = lineno;
    let _ = &mut header_line;
    // Direct-mapped cache of already-verified `tau` slices (exact slice match -> 0 false positives!).
    let mut ok_tau_slots: Vec<Vec<i32>> = Vec::new();
    const OK_TAU_MASK: usize = 4095;

    let finalize_axes = |axes: &mut Vec<Axis>,
                         axis_line: &[usize],
                         axes_finalized: &mut bool,
                         op_kw: &mut usize,
                         op_aw: &mut usize,
                         op_ker: &mut Vec<u64>,
                         op_member: &mut Vec<u64>,
                         op_acc: &mut Vec<u64>,
                         num_axes_i64: &mut i64,
                         sink: &mut S|
     -> Result<()> {
        if *axes_finalized {
            return Ok(());
        }
        *axes_finalized = true;
        let a_cnt = axes.len();
        *num_axes_i64 = a_cnt as i64;
        if a_cnt > 0 {
            // Check rank[img | kappa] == rank kappa without aw words; only re-run with aw on error.
            let rw = words_for(r);
            let nw = words_for(d + o);
            let aw = words_for(a_cnt);
            let mut elim = Elim::new(rw * 64, rw, nw, 0);
            let mut v = vec![0u64; elim.tw];
            let mut fail_a = None;
            for a in 0..a_cnt {
                v.fill(0);
                v[..rw].copy_from_slice(&axes[a].k);
                v[rw..rw + nw].copy_from_slice(&axes[a].img.w);
                if elim.reduce_or_insert(&mut v) && any_word(&v[rw..rw + nw]) {
                    fail_a = Some(a);
                    break;
                }
            }
            if let Some(bad_a) = fail_a {
                let mut elim2 = Elim::new(rw * 64, rw, nw, aw);
                let mut v2 = vec![0u64; elim2.tw];
                for a in 0..=bad_a {
                    v2.fill(0);
                    v2[..rw].copy_from_slice(&axes[a].k);
                    v2[rw..rw + nw].copy_from_slice(&axes[a].img.w);
                    set_bit(&mut v2, (rw + nw) * 64 + a);
                    if elim2.reduce_or_insert(&mut v2) && any_word(&v2[rw..rw + nw]) {
                        return Err(XtimError::xdem_file(
                            axis_line[a],
                            format!(
                                "header: rank[img | kappa] != rank kappa (axes {}: kappa sums to 0, img does not)",
                                axis_list(&v2[rw + nw..rw + nw + aw])
                            ),
                        ));
                    }
                }
            }
            // Build kernel of [kappa | hidden] for streaming check_operators.
            let mw = words_for(m);
            let mut elim_op = Elim::new((rw + mw) * 64, rw + mw, 0, aw);
            let mut vo = vec![0u64; elim_op.tw];
            let mut nk = 0usize;
            for a in 0..a_cnt {
                vo.fill(0);
                vo[..rw].copy_from_slice(&axes[a].k);
                for &hq in &axes[a].hidden {
                    set_bit(&mut vo, rw * 64 + hq as usize);
                }
                set_bit(&mut vo, (rw + mw) * 64 + a);
                if elim_op.reduce_or_insert(&mut vo) {
                    op_ker.extend_from_slice(&vo[rw + mw..rw + mw + aw]);
                    nk += 1;
                }
            }
            if nk > 0 {
                let kw = words_for(nk);
                *op_kw = kw;
                *op_aw = aw;
                op_member.resize(a_cnt * kw, 0);
                op_acc.resize(kw, 0);
                for j in 0..nk {
                    for w in 0..aw {
                        let mut x = op_ker[j * aw + w];
                        while x != 0 {
                            let a = w * 64 + x.trailing_zeros() as usize;
                            x &= x - 1;
                            set_bit(&mut op_member[a * kw..(a + 1) * kw], j);
                        }
                    }
                }
            }
        }
        sink.on_axes(d, o, r, m, tc, std::mem::take(axes))
    };

    loop {
        line.clear();
        if reader.read_line(&mut line).map_err(|e| XtimError::XdemFile(e.to_string()))? == 0 {
            break;
        }
        lineno += 1;
        let body = strip_line(&line);
        if body.is_empty() {
            continue;
        }
        let it = Item { lineno, body };
        let Some(h) = parse_head(body) else {
            return Err(XtimError::xdem_file(lineno, format!("unparseable line '{body}'")));
        };
        if h.name == "xdem" {
            return Err(XtimError::xdem_file(
                lineno,
                "an xdem header is only valid as the first line",
            ));
        }
        if h.name.eq_ignore_ascii_case("axis") {
            if h.name != "axis" {
                return Err(XtimError::xdem_file(
                    lineno,
                    format!("instruction '{}' (xdem spells it 'axis')", h.name),
                ));
            }
            if seen_error || axes_finalized {
                return Err(XtimError::xdem_file(lineno, "axis line after the first error line"));
            }
            Reader::canonical_spacing(&it)?;
            if h.has_tag {
                return Err(XtimError::xdem_file(lineno, "tags are not part of xdem 1"));
            }
            if h.has_args {
                return Err(XtimError::xdem_file(lineno, "an axis line takes no arguments"));
            }
            split_ws_ranges(h.rest, &mut tok_ranges);
            if tok_ranges.is_empty() {
                return Err(XtimError::xdem_file(lineno, "axis line without an axis id"));
            }
            let (t0a, t0b) = tok_ranges[0];
            let id = &h.rest[t0a..t0b];
            let a = if id.len() > 1 && id.as_bytes()[0] == b'Q' {
                int_canon(&id[1..], lineno)?
            } else {
                None
            };
            let Some(a) = a else {
                return Err(XtimError::xdem_file(lineno, format!("bad axis id '{id}'")));
            };
            if a as usize != axes.len() {
                return Err(XtimError::xdem_file(
                    lineno,
                    format!("axis Q{a} out of order (expected Q{})", axes.len()),
                ));
            }
            let mut ax = Axis {
                img: Bits::zeros(d + o),
                k: vec![0u64; words_for(r)],
                hidden: Vec::new(),
                b: 0,
            };
            let mut cur: i32 = -1;
            let mut next: i32 = 0;
            let mut cnt = 0usize;
            let mut prev: i64 = -1;
            let check_close = |cur: i32, cnt: usize| -> Result<()> {
                if cur == 0 && cnt == 0 {
                    return Err(XtimError::xdem_file(lineno, "sign takes only '-'"));
                }
                if cur > 0 && cnt == 0 {
                    return Err(XtimError::xdem_file(
                        lineno,
                        format!("empty {} field", AXIS_FIELDS[cur as usize]),
                    ));
                }
                Ok(())
            };
            for &(ta, tb) in &tok_ranges[1..] {
                let k = &h.rest[ta..tb];
                if let Some(kw) = AXIS_FIELDS.iter().position(|&f| f == k) {
                    let kw = kw as i32;
                    check_close(cur, cnt)?;
                    if kw < next {
                        return Err(XtimError::xdem_file(
                            lineno,
                            format!(
                                "{} field out of order (the fields are sign, img, kappa, hidden, each at most once)",
                                AXIS_FIELDS[kw as usize]
                            ),
                        ));
                    }
                    cur = kw;
                    next = kw + 1;
                    cnt = 0;
                    prev = -1;
                    continue;
                }
                if cur < 0 {
                    return Err(XtimError::xdem_file(
                        lineno,
                        format!("unknown axis field '{k}'"),
                    ));
                }
                if cur == 0 {
                    if k != "-" || cnt > 0 {
                        return Err(XtimError::xdem_file(lineno, "sign takes only '-'"));
                    }
                    ax.b = 1;
                    cnt = 1;
                    continue;
                }
                let col: i64 = if cur == 1 {
                    let b0 = k.as_bytes().first().copied().unwrap_or(0);
                    let j = if k.len() > 1 && (b0 == b'D' || b0 == b'L') {
                        int_canon(&k[1..], lineno)?
                    } else {
                        None
                    };
                    let Some(j) = j else {
                        return Err(XtimError::xdem_file(lineno, format!("img token '{k}'")));
                    };
                    if b0 == b'D' {
                        if j + shift >= d as i64 {
                            return Err(XtimError::xdem_file(
                                lineno,
                                format!("undeclared detector D{} (header: {d} detectors)", j + shift),
                            ));
                        }
                        j + shift
                    } else {
                        if j >= o as i64 {
                            return Err(XtimError::xdem_file(
                                lineno,
                                format!("undeclared observable L{j} (header: {o} observables)"),
                            ));
                        }
                        d as i64 + j
                    }
                } else {
                    let want = if cur == 2 { b'g' } else { b'h' };
                    let q = if k.len() > 1 && k.as_bytes()[0] == want {
                        int_canon(&k[1..], lineno)?
                    } else {
                        None
                    };
                    let Some(q) = q else {
                        return Err(XtimError::xdem_file(
                            lineno,
                            format!("{} token '{k}'", AXIS_FIELDS[cur as usize]),
                        ));
                    };
                    if cur == 2 && q >= r as i64 {
                        return Err(XtimError::xdem_file(
                            lineno,
                            format!("gauge qubit {k} out of range (header: gauge {r})"),
                        ));
                    }
                    if cur == 3 && q >= m as i64 {
                        return Err(XtimError::xdem_file(
                            lineno,
                            format!("hidden-syndrome qubit {k} out of range (header: hidden {m})"),
                        ));
                    }
                    q
                };
                if col == prev {
                    return Err(XtimError::xdem_file(
                        lineno,
                        format!("duplicate {k} in {} field", AXIS_FIELDS[cur as usize]),
                    ));
                }
                if col < prev {
                    return Err(XtimError::xdem_file(
                        lineno,
                        format!("unsorted {} field", AXIS_FIELDS[cur as usize]),
                    ));
                }
                prev = col;
                cnt += 1;
                if cur == 1 {
                    set_bit(&mut ax.img.w, col as usize);
                } else if cur == 2 {
                    set_bit(&mut ax.k, col as usize);
                } else {
                    ax.hidden.push(col as i32);
                }
            }
            check_close(cur, cnt)?;
            if !any_word(&ax.img.w) && !any_word(&ax.k) && ax.hidden.is_empty() {
                return Err(XtimError::xdem_file(lineno, format!("axis Q{a} has no qubit")));
            }
            axes.push(ax);
            axis_line.push(lineno);
            continue;
        }

        if h.name.eq_ignore_ascii_case("error") {
            finalize_axes(
                &mut axes,
                &axis_line,
                &mut axes_finalized,
                &mut op_kw,
                &mut op_aw,
                &mut op_ker,
                &mut op_member,
                &mut op_acc,
                &mut num_axes_i64,
                sink,
            )?;
            if h.has_tag {
                return Err(XtimError::xdem_file(lineno, "tags are not part of xdem 1"));
            }
            if !h.has_args {
                return Err(XtimError::xdem_file(
                    lineno,
                    format!(
                        "bad error probability '{}' (error instruction needs exactly one probability)",
                        h.args
                    ),
                ));
            }
            let p = if let Some(cached) = prob_cache.get(h.args) {
                cached
            } else {
                if !stim_args(h.args, &mut args) || args.len() != 1 {
                    return Err(XtimError::xdem_file(
                        lineno,
                        format!(
                            "bad error probability '{}' (error instruction needs exactly one probability)",
                            h.args
                        ),
                    ));
                }
                let pv = args[0];
                if !(0.0..=1.0).contains(&pv) {
                    let trimmed = h.args.trim_matches(|c| c == ' ' || c == '\t');
                    return Err(XtimError::xdem_file(
                        lineno,
                        format!("error probability {trimmed} outside [0, 1]"),
                    ));
                }
                prob_cache.put(h.args, pv);
                pv
            };
            tgt.clear();
            tau.clear();
            rot.clear();
            late.clear();
            let mut in_fields = false;
            let mut t_idx = 0usize;
            let mut prev_sep = false;
            let mut cur: i32 = -1;
            let mut next: i32 = 0;
            let mut cnt = 0usize;
            let mut prev: i64 = -1;
            let check_close = |cur: i32, cnt: usize| -> Result<()> {
                if cur >= 0 && cnt == 0 {
                    return Err(XtimError::xdem_file(
                        lineno,
                        format!("empty {} field", LINE_FIELDS[cur as usize]),
                    ));
                }
                Ok(())
            };
            for k in h.rest.split_ascii_whitespace() {
                let kb0 = k.as_bytes()[0];
                let kw_opt = match kb0 {
                    b'x' if k == "x" => Some(0i32),
                    b'r' if k == "rot" => Some(1i32),
                    b'l' if k == "late" => Some(2i32),
                    _ => None,
                };
                if !in_fields {
                    if let Some(kw) = kw_opt {
                        if prev_sep {
                            return Err(XtimError::xdem_file(
                                lineno,
                                "a separator (^) is the first or last target of the error instruction",
                            ));
                        }
                        if h.name != "error" {
                            return Err(XtimError::xdem_file(
                                lineno,
                                format!("instruction '{}' (xdem spells it 'error')", h.name),
                            ));
                        }
                        Reader::canonical_spacing(&it)?;
                        in_fields = true;
                        cur = kw;
                        next = cur + 1;
                        cnt = 0;
                        prev = -1;
                        continue;
                    }
                    if k == "^" {
                        if t_idx == 0 {
                            return Err(XtimError::xdem_file(
                                lineno,
                                "a separator (^) is the first or last target of the error instruction",
                            ));
                        }
                        if prev_sep {
                            return Err(XtimError::xdem_file(
                                lineno,
                                "adjacent separators (^ ^) in the error instruction",
                            ));
                        }
                        prev_sep = true;
                        t_idx += 1;
                        continue;
                    }
                    prev_sep = false;
                    t_idx += 1;
                    let pre = dl_prefix(k);
                    let j = if k.len() > 1 && pre.is_some() {
                        int_canon(&k[1..], lineno)?
                    } else {
                        None
                    };
                    let (Some(pre), Some(j)) = (pre, j) else {
                        return Err(XtimError::xdem_file(lineno, format!("bad error target '{k}'")));
                    };
                    if pre == b'D' {
                        let dd = j + shift;
                        if dd >= d as i64 {
                            return Err(XtimError::xdem_file(
                                lineno,
                                format!("undeclared detector D{dd} (header: {d} detectors)"),
                            ));
                        }
                        tgt.push(dd);
                    } else {
                        if j >= o as i64 {
                            return Err(XtimError::xdem_file(
                                lineno,
                                format!("undeclared observable L{j} (header: {o} observables)"),
                            ));
                        }
                        tgt.push(d as i64 + j);
                    }
                    continue;
                }
                if let Some(kw) = kw_opt {
                    check_close(cur, cnt)?;
                    if kw < next {
                        return Err(XtimError::xdem_file(
                            lineno,
                            format!(
                                "{} field out of order (the fields are x, rot, late, each at most once)",
                                LINE_FIELDS[kw as usize]
                            ),
                        ));
                    }
                    cur = kw;
                    next = kw + 1;
                    cnt = 0;
                    prev = -1;
                    continue;
                }
                let (a, e) = if cur == 0 {
                    let a = if k.len() > 1 && k.as_bytes()[0] == b'Q' {
                        int_canon(&k[1..], lineno)?
                    } else {
                        None
                    };
                    let Some(a) = a else {
                        return Err(XtimError::xdem_file(lineno, format!("x token '{k}'")));
                    };
                    (a, 0u8)
                } else {
                    let kb = k.as_bytes();
                    let a = if kb.len() > 2 && (kb[0] == b'+' || kb[0] == b'-') && kb[1] == b'Q' {
                        int_canon(&k[2..], lineno)?
                    } else {
                        None
                    };
                    let Some(a) = a else {
                        return Err(XtimError::xdem_file(
                            lineno,
                            format!("{} token '{k}'", LINE_FIELDS[cur as usize]),
                        ));
                    };
                    (a, if kb[0] == b'+' { 1u8 } else { 3u8 })
                };
                if a >= num_axes_i64 {
                    return Err(XtimError::xdem_file(lineno, format!("undeclared axis Q{a}")));
                }
                if a == prev {
                    return Err(XtimError::xdem_file(
                        lineno,
                        format!("axis Q{a} repeated in {}", LINE_FIELDS[cur as usize]),
                    ));
                }
                if a < prev {
                    return Err(XtimError::xdem_file(
                        lineno,
                        format!("unsorted {} field", LINE_FIELDS[cur as usize]),
                    ));
                }
                prev = a;
                cnt += 1;
                if cur == 0 {
                    tau.push(a as i32);
                } else if cur == 1 {
                    rot.push(Rot { axis: a as i32, e });
                } else {
                    late.push(Rot { axis: a as i32, e });
                }
            }
            if !in_fields && prev_sep {
                return Err(XtimError::xdem_file(
                    lineno,
                    "a separator (^) is the first or last target of the error instruction",
                ));
            }
            check_close(cur, cnt)?;
            flips.clear();
            let asc = tgt.windows(2).all(|w| w[1] > w[0]);
            if asc {
                flips.extend(tgt.iter().map(|&x| x as i32));
            } else {
                tgt.sort_unstable();
                let mut i = 0;
                while i < tgt.len() {
                    let mut j = i;
                    while j < tgt.len() && tgt[j] == tgt[i] {
                        j += 1;
                    }
                    if ((j - i) & 1) != 0 {
                        flips.push(tgt[i] as i32);
                    }
                    i = j;
                }
            }
            if op_kw > 0 && !tau.is_empty() {
                if ok_tau_slots.is_empty() {
                    ok_tau_slots.resize_with(OK_TAU_MASK + 1, Vec::new);
                }
                let mut h = tau.len() as u64 ^ 0x243F_6A88_85A3_08D3;
                for &ax in &tau {
                    h = (h ^ (ax as u64)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                }
                h ^= h >> 29;
                let slot = (h as usize) & OK_TAU_MASK;
                if ok_tau_slots[slot].as_slice() != tau.as_slice() {
                    if let Some(j) = check_op_member_xor(&tau, &op_member, op_kw, &mut op_acc) {
                        return Err(XtimError::xdem_file(
                            lineno,
                            format!(
                                "x field is not an operator (it anticommutes with an odd number of the axes {}, whose gauge and hidden-syndrome parts sum to 0)",
                                axis_list(&op_ker[j * op_aw..(j + 1) * op_aw])
                            ),
                        ));
                    }
                    ok_tau_slots[slot].clear();
                    ok_tau_slots[slot].extend_from_slice(&tau);
                }
            }
            seen_error = true;
            n_err += 1;
            sink.on_error(lineno, p, &flips, &tau, &rot, &late)?;
            continue;
        }

        // Handle detector / logical_observable / shift_detectors metadata lines.
        if h.has_tag {
            return Err(XtimError::xdem_file(lineno, "tags are not part of xdem 1"));
        }
        split_ws_ranges(h.rest, &mut tok_ranges);
        if h.has_args && !stim_args(h.args, &mut args) {
            return Err(XtimError::xdem_file(
                lineno,
                format!("bad argument '{}' (not a real number)", h.args),
            ));
        }
        if h.name.eq_ignore_ascii_case("detector") {
            if tok_ranges.len() != 1 {
                return Err(XtimError::xdem_file(
                    lineno,
                    format!("detector takes exactly 1 target, got {}", tok_ranges.len()),
                ));
            }
            let (ta, tb) = tok_ranges[0];
            let k = &h.rest[ta..tb];
            let j = if k.len() > 1 && dl_prefix(k) == Some(b'D') {
                int_canon(&k[1..], lineno)?
            } else {
                None
            };
            let Some(j) = j else {
                return Err(XtimError::xdem_file(lineno, format!("bad detector target '{k}'")));
            };
            if j + shift >= d as i64 {
                return Err(XtimError::xdem_file(
                    lineno,
                    format!("declares detector D{} (header: {d} detectors)", j + shift),
                ));
            }
        } else if h.name.eq_ignore_ascii_case("logical_observable") {
            if h.has_args {
                return Err(XtimError::xdem_file(
                    lineno,
                    "logical_observable takes no arguments",
                ));
            }
            if tok_ranges.len() != 1 {
                return Err(XtimError::xdem_file(
                    lineno,
                    format!(
                        "logical_observable takes exactly 1 target, got {}",
                        tok_ranges.len()
                    ),
                ));
            }
            let (ta, tb) = tok_ranges[0];
            let k = &h.rest[ta..tb];
            let j = if k.len() > 1 && dl_prefix(k) == Some(b'L') {
                int_canon(&k[1..], lineno)?
            } else {
                None
            };
            let Some(j) = j else {
                return Err(XtimError::xdem_file(
                    lineno,
                    format!("bad logical_observable target '{k}'"),
                ));
            };
            if j >= o as i64 {
                return Err(XtimError::xdem_file(
                    lineno,
                    format!("declares observable L{j} (header: {o} observables)"),
                ));
            }
        } else if h.name.eq_ignore_ascii_case("shift_detectors") {
            if tok_ranges.len() != 1 {
                return Err(XtimError::xdem_file(
                    lineno,
                    "shift_detectors needs exactly one target",
                ));
            }
            let (ta, tb) = tok_ranges[0];
            let t0 = &h.rest[ta..tb];
            let Some(k) = int_canon(t0, lineno)? else {
                return Err(XtimError::xdem_file(
                    lineno,
                    format!("bad shift_detectors target '{t0}'"),
                ));
            };
            shift = (shift + k).min(SHIFT_SAT);
        } else {
            return Err(XtimError::xdem_file(
                lineno,
                format!("unknown instruction '{}'", h.name),
            ));
        }
    }

    finalize_axes(
        &mut axes,
        &axis_line,
        &mut axes_finalized,
        &mut op_kw,
        &mut op_aw,
        &mut op_ker,
        &mut op_member,
        &mut op_acc,
        &mut num_axes_i64,
        sink,
    )?;
    if tc > n_err {
        return Err(XtimError::xdem_file(
            header_line,
            format!("tc {tc} out of range (the file has {n_err} error lines)"),
        ));
    }
    Ok(true)
}

const TWO_DIGITS: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

#[inline]
pub(crate) fn push_u32(out: &mut String, mut v: u32) {
    let mut buf = [0u8; 10];
    let mut i = 10usize;
    while v >= 100 {
        let r = ((v % 100) as usize) * 2;
        v /= 100;
        i -= 2;
        buf[i] = TWO_DIGITS[r];
        buf[i + 1] = TWO_DIGITS[r + 1];
    }
    if v >= 10 {
        let r = (v as usize) * 2;
        i -= 2;
        buf[i] = TWO_DIGITS[r];
        buf[i + 1] = TWO_DIGITS[r + 1];
    } else {
        i -= 1;
        buf[i] = b'0' + v as u8;
    }
    // SAFETY: digits are valid ASCII UTF-8.
    out.push_str(unsafe { std::str::from_utf8_unchecked(&buf[i..]) });
}

/// Emit canonical `.xdem` v1 text (fixed point of `parse`), optionally inserting a
/// `# ...` comment line immediately after the header without shifting the output buffer.
pub fn emit_with_comment(f: &XdemFile, header_comment: Option<&str>) -> String {
    let cap = 64
        + header_comment.map_or(0, |s| s.len() + 1)
        + 48 * f.axes.len()
        + 8 * (f.num_lines() * 4
            + f.flip_cols.len()
            + f.tau_ax.len()
            + f.rot.len()
            + f.late.len())
        + 24 * f.num_lines();
    let mut out = String::with_capacity(cap);
    out.push_str("xdem 1 detectors ");
    push_u32(&mut out, f.d as u32);
    out.push_str(" observables ");
    push_u32(&mut out, f.o as u32);
    out.push_str(" gauge ");
    push_u32(&mut out, f.r as u32);
    out.push_str(" hidden ");
    push_u32(&mut out, f.m as u32);
    out.push_str(" tc ");
    push_u32(&mut out, f.tc as u32);
    out.push('\n');
    if let Some(c) = header_comment {
        out.push_str(c);
        if !c.ends_with('\n') {
            out.push('\n');
        }
    }
    let d = f.d;
    let push_target = |out: &mut String, j: usize| {
        if j < d {
            out.push_str(" D");
            push_u32(out, j as u32);
        } else {
            out.push_str(" L");
            push_u32(out, (j - d) as u32);
        }
    };
    for (a, ax) in f.axes.iter().enumerate() {
        out.push_str("axis Q");
        push_u32(&mut out, a as u32);
        if ax.b != 0 {
            out.push_str(" sign -");
        }
        let mut kw = " img";
        for (w, &word) in ax.img.w.iter().enumerate() {
            let mut x = word;
            while x != 0 {
                let bit = x.trailing_zeros() as usize;
                x &= x - 1;
                out.push_str(kw);
                kw = "";
                push_target(&mut out, w * 64 + bit);
            }
        }
        kw = " gauge";
        for (w, &word) in ax.k.iter().enumerate() {
            let mut x = word;
            while x != 0 {
                let bit = x.trailing_zeros() as usize;
                x &= x - 1;
                out.push_str(kw);
                kw = "";
                out.push_str(" g");
                push_u32(&mut out, (w * 64 + bit) as u32);
            }
        }
        kw = " hidden";
        for &h in &ax.hidden {
            out.push_str(kw);
            kw = "";
            out.push_str(" h");
            push_u32(&mut out, h as u32);
        }
        out.push('\n');
    }
    let mut p_cache_key = [u64::MAX; 64];
    let mut p_cache_buf = [[0u8; 32]; 64];
    let mut p_cache_len = [0u8; 64];
    let mut p_tmp = String::with_capacity(32);
    for i in 0..f.num_lines() {
        out.push_str("error(");
        let p = f.p[i];
        let bits = p.to_bits();
        let slot = ((bits.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 58) as usize;
        if p_cache_key[slot] == bits && p_cache_len[slot] != 0 {
            let n = p_cache_len[slot] as usize;
            // SAFETY: cached bytes came from push_g17 (ASCII).
            out.push_str(unsafe { std::str::from_utf8_unchecked(&p_cache_buf[slot][..n]) });
        } else {
            p_tmp.clear();
            push_g17(&mut p_tmp, p);
            out.push_str(&p_tmp);
            let b = p_tmp.as_bytes();
            if b.len() <= 32 {
                p_cache_key[slot] = bits;
                p_cache_buf[slot][..b.len()].copy_from_slice(b);
                p_cache_len[slot] = b.len() as u8;
            }
        }
        out.push(')');
        for &col in &f.flip_cols[f.flip_off[i] as usize..f.flip_off[i + 1] as usize] {
            push_target(&mut out, col as usize);
        }
        let t0 = f.tau_off[i] as usize;
        let t1 = f.tau_off[i + 1] as usize;
        if t0 < t1 {
            out.push_str(" x");
            for &ax in &f.tau_ax[t0..t1] {
                out.push_str(" Q");
                push_u32(&mut out, ax as u32);
            }
        }
        let r0 = f.rot_off[i] as usize;
        let r1 = f.rot_off[i + 1] as usize;
        if r0 < r1 {
            out.push_str(" rot");
            for r in &f.rot[r0..r1] {
                out.push_str(if r.e == 1 { " +Q" } else { " -Q" });
                push_u32(&mut out, r.axis as u32);
            }
        }
        let l0 = f.late_off[i] as usize;
        let l1 = f.late_off[i + 1] as usize;
        if l0 < l1 {
            out.push_str(" late");
            for r in &f.late[l0..l1] {
                out.push_str(if r.e == 1 { " +Q" } else { " -Q" });
                push_u32(&mut out, r.axis as u32);
            }
        }
        out.push('\n');
    }
    out
}

/// Emit canonical `.xdem` v1 text (fixed point of `parse`).
pub fn emit(f: &XdemFile) -> String {
    emit_with_comment(f, None)
}

/// Ordered cocycle composition of error lines (SPEC §1.2). Pairs cancel (`M_i^2 = I`).
pub fn compose(f: &XdemFile, ids_in: &[i32]) -> Result<Composed> {
    for &id in ids_in {
        if id < 0 || id as usize >= f.num_lines() {
            return Err(XtimError::XdemFile(format!(
                "xdem: line id {id} out of range (the file has {} error lines)",
                f.num_lines()
            )));
        }
    }
    let mut ids = ids_in.to_vec();
    ids.sort_unstable();
    // In-place pair cancellation (M_i^2 = I).
    let mut w_len = 0usize;
    for r in 0..ids.len() {
        let id = ids[r];
        if w_len > 0 && ids[w_len - 1] == id {
            w_len -= 1;
        } else {
            ids[w_len] = id;
            w_len += 1;
        }
    }
    ids.truncate(w_len);

    let a_cnt = f.axes.len();
    let mut c = Composed {
        flip: Bits::zeros(f.d + f.o),
        tau: vec![0u64; words_for(a_cnt)],
        eta: Vec::new(),
    };
    let mut total_rot = 0usize;
    for &id in &ids {
        let idx = id as usize;
        total_rot += (f.rot_off[idx + 1] - f.rot_off[idx]) as usize
            + (f.late_off[idx + 1] - f.late_off[idx]) as usize;
    }
    if total_rot > 0 && total_rot * 8 < a_cnt {
        let mut raw_eta: Vec<(usize, u8)> = Vec::with_capacity(total_rot);
        for &id in &ids {
            let idx = id as usize;
            for slice in [
                &f.rot[f.rot_off[idx] as usize..f.rot_off[idx + 1] as usize],
                &f.late[f.late_off[idx] as usize..f.late_off[idx + 1] as usize],
            ] {
                for r in slice {
                    let a = r.axis as usize;
                    let neg = bit_at(&c.tau, a);
                    raw_eta.push((a, if neg { 4 - r.e } else { r.e }));
                }
            }
            for &j in &f.flip_cols[f.flip_off[idx] as usize..f.flip_off[idx + 1] as usize] {
                let ju = j as usize;
                c.flip.w[ju >> 6] ^= 1u64 << (ju & 63);
            }
            for &a in &f.tau_ax[f.tau_off[idx] as usize..f.tau_off[idx + 1] as usize] {
                let au = a as usize;
                c.tau[au >> 6] ^= 1u64 << (au & 63);
            }
        }
        raw_eta.sort_unstable_by_key(|&(a, _)| a);
        let mut k = 0usize;
        while k < raw_eta.len() {
            let a = raw_eta[k].0;
            let mut e = raw_eta[k].1;
            k += 1;
            while k < raw_eta.len() && raw_eta[k].0 == a {
                e = e.wrapping_add(raw_eta[k].1) & 3;
                k += 1;
            }
            e &= 3;
            if e != 0 {
                c.eta.push((a, e));
            }
        }
    } else {
        let mut eta = vec![0u8; a_cnt];
        for &id in &ids {
            let idx = id as usize;
            for slice in [
                &f.rot[f.rot_off[idx] as usize..f.rot_off[idx + 1] as usize],
                &f.late[f.late_off[idx] as usize..f.late_off[idx + 1] as usize],
            ] {
                for r in slice {
                    let a = r.axis as usize;
                    let neg = bit_at(&c.tau, a);
                    eta[a] = eta[a].wrapping_add(if neg { 4 - r.e } else { r.e }) & 3;
                }
            }
            for &j in &f.flip_cols[f.flip_off[idx] as usize..f.flip_off[idx + 1] as usize] {
                let ju = j as usize;
                c.flip.w[ju >> 6] ^= 1u64 << (ju & 63);
            }
            for &a in &f.tau_ax[f.tau_off[idx] as usize..f.tau_off[idx + 1] as usize] {
                let au = a as usize;
                c.tau[au >> 6] ^= 1u64 << (au & 63);
            }
        }
        for (a, &e) in eta.iter().enumerate() {
            if e != 0 {
                c.eta.push((a, e));
            }
        }
    }
    Ok(c)
}

/// Stabilizer outcome law of a composite (SPEC §1.3) into reusable scratch buffers.
pub fn law_into(
    d: usize,
    o: usize,
    r: usize,
    ax: &AxisView<'_>,
    c: &Composed,
    s: &mut LawScratch,
) -> Result<()> {
    let n = d + o;
    let nw = words_for(n);
    s.off.clear();
    s.off.extend_from_slice(&c.flip.w);
    s.off.resize(nw, 0);
    s.rank = 0;
    s.odd.clear();
    s.odd_e.clear();

    for &(a, e) in &c.eta {
        if e == 2 {
            let img = &ax.get(a).img.w;
            for w in 0..nw {
                s.off[w] ^= img[w];
            }
        } else {
            s.odd.push(a);
            s.odd_e.push(e);
        }
    }
    if s.odd.is_empty() {
        s.coins.clear();
        return Ok(());
    }

    s.rows.clear();
    s.rows.resize(r * nw, 0);
    let mut row_nz = vec![0u64; words_for(r)];
    for &a in &s.odd {
        let axis = ax.get(a);
        let img = &axis.img.w;
        for (kw, &word) in axis.k.iter().enumerate() {
            let mut y = word;
            while y != 0 {
                let bit = y.trailing_zeros() as usize;
                let row_idx = kw * 64 + bit;
                y &= y - 1;
                row_nz[kw] |= 1u64 << bit;
                let base = row_idx * nw;
                for w in 0..nw {
                    s.rows[base + w] ^= img[w];
                }
            }
        }
    }

    s.piv.clear();
    s.crow.clear();
    s.pm.clear();
    s.pm.resize(nw, 0);
    s.prow.resize(n, 0);
    let mut seen_mask = vec![0u64; nw];

    for (rw, &rmask) in row_nz.iter().enumerate() {
        let mut rm = rmask;
        while rm != 0 {
            let j = rw * 64 + rm.trailing_zeros() as usize;
            rm &= rm - 1;
            // Reduce row j in place.
            let rj = j * nw;
            for w in 0..nw {
                let mut y = s.rows[rj + w] & s.pm[w];
                while y != 0 {
                    let p = w * 64 + y.trailing_zeros() as usize;
                    y &= y - 1;
                    let ci = s.prow[p] * nw;
                    for v in 0..nw {
                        s.rows[rj + v] ^= s.rows[ci + v];
                    }
                }
            }
            let Some(p) = highest(&s.rows[rj..rj + nw]) else {
                continue;
            };
            let pw = p >> 6;
            let pb = 1u64 << (p & 63);
            if (seen_mask[pw] & pb) != 0 {
                for &cr in &s.crow {
                    let ci = cr * nw;
                    if (s.rows[ci + pw] & pb) != 0 {
                        for w in 0..nw {
                            s.rows[ci + w] ^= s.rows[rj + w];
                            seen_mask[w] |= s.rows[ci + w];
                        }
                    }
                }
            }
            for w in 0..nw {
                seen_mask[w] |= s.rows[rj + w];
            }
            s.crow.push(j);
            s.piv.push(p);
            s.pm[pw] ^= pb;
            s.prow[p] = j;
        }
    }

    let nc = s.piv.len();
    s.lo.clear();
    s.lo.resize(nw, 0);
    s.hi.clear();
    s.hi.resize(nw, 0);
    s.bb.clear();
    s.bb.resize(nw, 0);
    s.u.resize(nw, 0);

    let m = s.odd.len();
    let mw = words_for(m);
    if s.cols.len() < n * mw {
        s.cols.resize(n * mw, 0);
    }
    let mut u_union = vec![0u64; nw];

    for t in 0..m {
        let axis = ax.get(s.odd[t]);
        s.u[..nw].copy_from_slice(&axis.img.w[..nw]);
        for w in 0..nw {
            let mut y = s.u[w] & s.pm[w];
            while y != 0 {
                let p = w * 64 + y.trailing_zeros() as usize;
                y &= y - 1;
                let ci = s.prow[p] * nw;
                for v in 0..nw {
                    s.u[v] ^= s.rows[ci + v];
                }
            }
        }
        let tb = 1u64 << (t & 63);
        let tw = t >> 6;
        let e3 = if s.odd_e[t] == 3 { !0u64 } else { 0u64 };
        let bm = if axis.b != 0 { !0u64 } else { 0u64 };
        for w in 0..nw {
            let uw = s.u[w];
            if uw != 0 {
                let newly = uw & !u_union[w];
                if newly != 0 {
                    let mut ny = newly;
                    while ny != 0 {
                        let j = w * 64 + ny.trailing_zeros() as usize;
                        ny &= ny - 1;
                        s.cols[j * mw..(j + 1) * mw].fill(0);
                    }
                    u_union[w] |= newly;
                }
                let mut y = uw;
                while y != 0 {
                    let j = w * 64 + y.trailing_zeros() as usize;
                    y &= y - 1;
                    s.cols[j * mw + tw] |= tb;
                }
                let carry = s.lo[w] & uw;
                s.lo[w] ^= uw;
                s.hi[w] ^= carry ^ (e3 & uw);
                s.bb[w] ^= bm & uw;
            }
        }
    }

    // W-phase linearity & self-orthogonality internal check (lowest-bit echelon, sparse over u_union).
    s.basis.clear();
    s.bpm.clear();
    s.bpm.resize(mw, 0);
    s.brow.resize(m, 0);
    let mut nb = 0usize;
    for w_u in 0..nw {
        let mut uy = u_union[w_u];
        while uy != 0 {
            let j = w_u * 64 + uy.trailing_zeros() as usize;
            uy &= uy - 1;
            let cj0 = j * mw;
            for w in 0..mw {
                loop {
                    let y = s.cols[cj0 + w] & s.bpm[w];
                    if y == 0 {
                        break;
                    }
                    let p = w * 64 + y.trailing_zeros() as usize;
                    let bk = s.brow[p] * mw;
                    for v in w..mw {
                        s.cols[cj0 + v] ^= s.basis[bk + v];
                    }
                }
            }
            let mut p_opt = None;
            for w in 0..mw {
                if s.cols[cj0 + w] != 0 {
                    p_opt = Some(w * 64 + s.cols[cj0 + w].trailing_zeros() as usize);
                    break;
                }
            }
            let Some(p) = p_opt else {
                continue;
            };
            let pw = p >> 6;
            for k in 0..nb {
                let bk = k * mw;
                let mut acc = 0u64;
                for w in pw..mw {
                    acc ^= s.basis[bk + w] & s.cols[cj0 + w];
                }
                if (acc.count_ones() & 1) != 0 {
                    return Err(XtimError::Internal(
                        "xdem law: W phase not linear (odd axes' images not pairwise even on W)"
                            .to_string(),
                    ));
                }
            }
            let mut self_acc = 0u64;
            for w in pw..mw {
                self_acc ^= s.cols[cj0 + w];
            }
            if (self_acc.count_ones() & 1) != 0 {
                return Err(XtimError::Internal(
                    "xdem law: odd phase on W (file's k vectors admit an odd dependency)"
                        .to_string(),
                ));
            }
            let pb = 1u64 << (p & 63);
            s.basis.extend_from_slice(&s.cols[cj0..cj0 + mw]);
            s.bpm[pw] |= pb;
            s.brow[p] = nb;
            nb += 1;
        }
    }

    for w in 0..nw {
        if (s.lo[w] & !s.pm[w]) != 0 {
            return Err(XtimError::Internal(
                "xdem law: odd phase on W (file's k vectors admit an odd dependency)".to_string(),
            ));
        }
        s.off[w] ^= (s.hi[w] ^ s.bb[w]) & !s.pm[w];
    }
    // Reduce s.off modulo coins.
    for w in 0..nw {
        let mut y = s.off[w] & s.pm[w];
        while y != 0 {
            let p = w * 64 + y.trailing_zeros() as usize;
            y &= y - 1;
            let ci = s.prow[p] * nw;
            for v in 0..nw {
                s.off[v] ^= s.rows[ci + v];
            }
        }
    }

    s.ord.clear();
    s.ord.extend(0..nc);
    let piv = &s.piv;
    s.ord.sort_unstable_by(|&x, &y| piv[y].cmp(&piv[x]));
    s.coins.resize(nc * nw, 0);
    for (i, &oi) in s.ord.iter().enumerate() {
        let ci = s.crow[oi] * nw;
        s.coins[i * nw..(i + 1) * nw].copy_from_slice(&s.rows[ci..ci + nw]);
    }
    s.rank = nc;
    Ok(())
}

pub fn law(f: &XdemFile, c: &Composed) -> Result<Law> {
    let mut s = LawScratch::default();
    let av = AxisView {
        base: &f.axes,
        extra: &[],
    };
    law_into(f.d, f.o, f.r, &av, c, &mut s)?;
    let nw = words_for(f.d + f.o);
    let mut coins = Vec::with_capacity(s.rank);
    for i in 0..s.rank {
        coins.push(Bits {
            w: s.coins[i * nw..(i + 1) * nw].to_vec(),
        });
    }
    Ok(Law {
        offset: Bits { w: s.off },
        coins,
    })
}

pub fn late_axes(f: &XdemFile) -> Vec<usize> {
    let mut seen = vec![false; f.axes.len()];
    for r in &f.late {
        seen[r.axis as usize] = true;
    }
    seen.into_iter()
        .enumerate()
        .filter_map(|(a, s)| s.then_some(a))
        .collect()
}

pub(crate) fn r2b_available_with_late(f: &XdemFile, late_ax: &[usize]) -> (bool, String) {
    for i in f.tc..f.num_lines() {
        let f0 = f.flip_off[i] as usize;
        let f1 = f.flip_off[i + 1] as usize;
        if f0 < f1 && (f.flip_cols[f0] as usize) < f.d {
            return (
                false,
                format!(
                    "line {} (index ≥ tc) flips detector D{}",
                    f.src_line[i], f.flip_cols[f0]
                ),
            );
        }
        if f.rot_off[i] < f.rot_off[i + 1] || f.late_off[i] < f.late_off[i + 1] {
            return (
                false,
                format!("line {} (index ≥ tc) carries a rotation", f.src_line[i]),
            );
        }
    }
    for &a in late_ax {
        let img = &f.axes[a].img;
        for (w, &word) in img.w.iter().enumerate() {
            if word != 0 {
                let j = w * 64 + word.trailing_zeros() as usize;
                if j < f.d {
                    return (
                        false,
                        format!("late axis Q{a} has detector D{j} in its img"),
                    );
                }
                break;
            }
        }
    }
    (true, String::new())
}

pub fn r2b_available(f: &XdemFile) -> (bool, String) {
    let late_ax = late_axes(f);
    r2b_available_with_late(f, &late_ax)
}

pub fn invisible_residues(f: &XdemFile) -> usize {
    let nw = words_for(f.d + f.o);
    if nw == 0 || f.o == 0 {
        return 0;
    }
    let mut in_rot = vec![false; f.axes.len()];
    for r in &f.rot {
        in_rot[r.axis as usize] = true;
    }
    // Single lowest-bit Elim: detector bits [0..f.d) occupy the lowest bit indices, so all
    // detector pivots are chosen before any observable pivot >= f.d. The count of pivots >= f.d
    // is identically rank(full) - rank(det).
    let mut elim = Elim::new(nw * 64, nw, 0, 0);
    let mut buf = vec![0u64; nw];
    for (a, &flag) in in_rot.iter().enumerate() {
        if !flag {
            continue;
        }
        buf.copy_from_slice(&f.axes[a].img.w[..nw]);
        elim.reduce_or_insert(&mut buf);
    }
    elim.prow[f.d..f.d + f.o]
        .iter()
        .filter(|&&r| r >= 0)
        .count()
}

fn xor_into(a: &mut [u64], b: &[u64]) {
    for (x, &y) in a.iter_mut().zip(b.iter()) {
        *x ^= y;
    }
}

fn low_masked(v: &[u64], m: &[u64]) -> Option<usize> {
    for (w, (&x, &mw)) in v.iter().zip(m.iter()).enumerate() {
        let masked = x & mw;
        if masked != 0 {
            return Some(w * 64 + masked.trailing_zeros() as usize);
        }
    }
    None
}

fn any_masked(v: &[u64], m: &[u64]) -> bool {
    v.iter().zip(m.iter()).any(|(&x, &mw)| (x & mw) != 0)
}

fn split_on_flat(
    rows: &[u64],
    nrows: usize,
    w: usize,
    m: &[u64],
) -> (Vec<usize>, Vec<u64>, Vec<u64>, usize) {
    let mut p_piv: Vec<usize> = Vec::new();
    let mut p_rows: Vec<u64> = Vec::new();
    let mut k_rows: Vec<u64> = Vec::new();
    let mut nk = 0usize;
    let mut v = vec![0u64; w];
    for r in 0..nrows {
        v.copy_from_slice(&rows[r * w..(r + 1) * w]);
        for (i, &c) in p_piv.iter().enumerate() {
            if bit_at(&v, c) {
                xor_into(&mut v, &p_rows[i * w..(i + 1) * w]);
            }
        }
        if let Some(c) = low_masked(&v, m) {
            p_piv.push(c);
            p_rows.extend_from_slice(&v);
        } else if any_word(&v) {
            k_rows.extend_from_slice(&v);
            nk += 1;
        }
    }
    (p_piv, p_rows, k_rows, nk)
}

fn reduce_by_flat(v: &mut [u64], piv: &[usize], rows: &[u64], w: usize) {
    for (i, &c) in piv.iter().enumerate() {
        if bit_at(v, c) {
            xor_into(v, &rows[i * w..(i + 1) * w]);
        }
    }
}

/// Condition an outcome law `offset + span(coins)` on a post-selection detector mask (docs/xdem.md §3.1).
pub fn law_summary(
    d: usize,
    o: usize,
    offset: &Bits,
    coins: &[Bits],
    mask: &[u8],
) -> Result<LawSummary> {
    let n = d + o;
    let w = words_for(n);
    if offset.w.len() != w || mask.len() != d {
        return Err(XtimError::InvalidArg(
            "xdem law_summary: offset / mask size mismatch".to_string(),
        ));
    }
    let mut r_piv: Vec<usize> = Vec::with_capacity(coins.len());
    let mut r_rows: Vec<u64> = Vec::with_capacity(coins.len() * w);
    let mut v = vec![0u64; w];
    for cb in coins {
        if cb.w.len() != w {
            return Err(XtimError::InvalidArg(
                "xdem law_summary: coin size mismatch".to_string(),
            ));
        }
        v.copy_from_slice(&cb.w);
        for (i, &c) in r_piv.iter().enumerate() {
            if bit_at(&v, c) {
                xor_into(&mut v, &r_rows[i * w..(i + 1) * w]);
            }
        }
        let Some(h) = highest(&v) else {
            continue;
        };
        let nr = r_piv.len();
        for i in 0..nr {
            let row = &mut r_rows[i * w..(i + 1) * w];
            if bit_at(row, h) {
                xor_into(row, &v);
            }
        }
        r_piv.push(h);
        r_rows.extend_from_slice(&v);
    }
    let nr = r_piv.len();
    let mut ord: Vec<usize> = (0..nr).collect();
    ord.sort_unstable_by(|&a, &b| r_piv[b].cmp(&r_piv[a]));
    let mut basis_piv = Vec::with_capacity(nr);
    let mut basis_flat = Vec::with_capacity(nr * w);
    let mut out_coins = Vec::with_capacity(nr);
    for &idx in &ord {
        basis_piv.push(r_piv[idx]);
        let row = &r_rows[idx * w..(idx + 1) * w];
        basis_flat.extend_from_slice(row);
        out_coins.push(Bits { w: row.to_vec() });
    }
    let mut off = offset.w.clone();
    reduce_by_flat(&mut off, &basis_piv, &basis_flat, w);

    let mut m_mask = vec![0u64; w];
    let mut o_mask = vec![0u64; w];
    for det in 0..d {
        if mask[det] != 0 {
            set_bit(&mut m_mask, det);
        }
    }
    for j in d..n {
        set_bit(&mut o_mask, j);
    }

    let (p_piv, p_rows, k_rows, nk) = split_on_flat(&basis_flat, nr, w, &m_mask);
    let mut x = off.clone();
    reduce_by_flat(&mut x, &p_piv, &p_rows, w);
    let mut obs_one = vec![f64::NAN; o];
    if any_masked(&x, &m_mask) {
        return Ok(LawSummary {
            offset: Bits { w: off },
            coins: out_coins,
            accept: 0.0,
            obs_one,
            obs_all_zero: f64::NAN,
        });
    }
    let accept = pow2_neg(p_piv.len());
    let mut any_k = vec![0u64; w];
    for i in 0..nk {
        let k = &k_rows[i * w..(i + 1) * w];
        for wi in 0..w {
            any_k[wi] |= k[wi];
        }
    }
    for obs in 0..o {
        let j = d + obs;
        obs_one[obs] = if bit_at(&any_k, j) {
            0.5
        } else if bit_at(&x, j) {
            1.0
        } else {
            0.0
        };
    }
    let (p2_piv, p2_rows, _, _) = split_on_flat(&k_rows, nk, w, &o_mask);
    let mut y = x;
    reduce_by_flat(&mut y, &p2_piv, &p2_rows, w);
    let obs_all_zero = if any_masked(&y, &o_mask) {
        0.0
    } else {
        pow2_neg(p2_piv.len())
    };
    Ok(LawSummary {
        offset: Bits { w: off },
        coins: out_coins,
        accept,
        obs_one,
        obs_all_zero,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_xdem_eq(a: &XdemFile, b: &XdemFile) {
        assert_eq!(a.extended, b.extended);
        assert_eq!(a.d, b.d);
        assert_eq!(a.o, b.o);
        assert_eq!(a.r, b.r);
        assert_eq!(a.m, b.m);
        assert_eq!(a.tc, b.tc);
        assert_eq!(a.axes, b.axes);
        assert_eq!(a.p, b.p);
        assert_eq!(a.flip_off, b.flip_off);
        assert_eq!(a.flip_cols, b.flip_cols);
        assert_eq!(a.tau_off, b.tau_off);
        assert_eq!(a.tau_ax, b.tau_ax);
        assert_eq!(a.rot_off, b.rot_off);
        assert_eq!(a.rot, b.rot);
        assert_eq!(a.late_off, b.late_off);
        assert_eq!(a.late, b.late);
        assert_eq!(a.src_line, b.src_line);
    }

    #[test]
    fn test_fast_parse_single_and_parallel_chunks_parity() {
        // Build a > 300 KiB valid .xdem v1 file with blank/comment lines, unsorted/duplicate
        // flips, x/rot/late fields, and nontrivial operator kernel (a_cnt > r + m).
        let mut s = String::with_capacity(400_000);
        s.push_str("# leading comment\n\n");
        s.push_str("xdem 1 detectors 8 observables 2 gauge 2 hidden 1 tc 10\n");
        s.push_str("axis Q0 img D0 gauge g0\n");
        s.push_str("axis Q1 sign - img D1 L0 gauge g1 hidden h0\n");
        s.push_str("axis Q2 img D0 D1 L0 gauge g0 g1 hidden h0\n");
        s.push_str("\n# comment before body\n");
        for i in 0..12000usize {
            if i % 500 == 17 {
                s.push_str("  # mid-body comment\n\n");
            }
            match i % 5 {
                0 => s.push_str(&format!(
                    "error(0.001) D{} L{} x Q0 Q1 rot +Q0 -Q2\n",
                    i % 8,
                    i % 2
                )),
                1 => s.push_str(&format!(
                    "error(0.0025) D{} D{} D{} x Q0 Q2 late -Q1\n",
                    (i + 3) % 8,
                    i % 8,
                    (i + 3) % 8
                )),
                2 => s.push_str("error(1e-5) x Q1 Q2 rot +Q1 late +Q2\n"),
                3 => s.push_str(&format!("error(0.05) D{} D{}\n", i % 8, (i + 1) % 8)),
                _ => s.push_str("error(0)\n"),
            }
        }
        assert!(s.len() > 256 * 1024, "must exercise parallel chunking");

        let fast = try_parse_xdem_v1_fast(&s)
            .unwrap()
            .expect("fast path should succeed on canonical xdem");
        let slow = Reader::new(&s).run().unwrap();
        assert_xdem_eq(&fast, &slow);

        // Single-chunk small file parity too.
        let small = &s[..s[..2000].rfind('\n').unwrap() + 1];
        let fast_small = try_parse_xdem_v1_fast(small)
            .unwrap()
            .expect("fast path should succeed on small canonical xdem");
        let slow_small = Reader::new(small).run().unwrap();
        assert_xdem_eq(&fast_small, &slow_small);

        // Invalid operator parity must bail out of fast path and match Reader error verbatim.
        let bad_op = "xdem 1 detectors 2 observables 0 gauge 1 hidden 0 tc 1\n\
                      axis Q0 img D0 gauge g0\n\
                      axis Q1 img D0 gauge g0\n\
                      error(0.01) D0 x Q0\n";
        assert!(try_parse_xdem_v1_fast(bad_op).unwrap().is_none());
        let err_fast = parse(bad_op).unwrap_err().to_string();
        let err_slow = Reader::new(bad_op).run().unwrap_err().to_string();
        assert_eq!(err_fast, err_slow);
    }
}
