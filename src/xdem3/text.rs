//! Canonical `xdem 3` text emitter and strict parser.
//!
//! Grammar:
//! ```text
//! xdem 3 detectors <D> observables <O> gauge <r> hidden <m> tc <tc> rtc <rtc> fwd <Nf> bwd <Nb>
//! axis Q<a> [sign -] [img D.. L..] [gauge g..] [hidden h..] [x F<p> ^ B<q> | x F<p> | x B<q>]
//! axis Q<a> = Q<p0> ^ Q<p1> [^ Q<p2>]
//! F<dst> = F<a> ^ F<b>
//! B<dst> = B<a> ^ B<b>
//! rot +Q<a> if F<k>      rot -Q<a> if F<k>
//! input <ext_id> [D..] [L..] [F..] [B..]
//! error(<p>) [D..] [L..] [F..] [B..]
//! ```
//! The emitter is canonical (header, axes, `F`, `B`, rots, lines; every list strictly ascending).
//! The parser accepts record types in any order and target lists in any order, but rejects
//! duplicates, out-of-range indices, re-definitions and malformed tokens.

use super::{Csr, FactoredXdem, NONE};
use crate::error::{Result, XtimError};

#[inline]
fn push_u(out: &mut Vec<u8>, mut v: u32) {
    let mut buf = [0u8; 10];
    let mut i = 10;
    loop {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    out.extend_from_slice(&buf[i..]);
}

#[inline]
fn push_list(out: &mut Vec<u8>, tag: u8, list: &[u32]) {
    for &v in list {
        out.push(b' ');
        out.push(tag);
        push_u(out, v);
    }
}

/// Shortest round-trip plain decimal for a probability (never exponent notation, so every
/// decimal parser accepts it).
pub fn format_prob(p: f64) -> String {
    format!("{p}")
}

/// Emit canonical `xdem 3` text.
pub fn emit(f: &FactoredXdem) -> Vec<u8> {
    let est = 64
        + f.num_axes() * 24
        + (f.ax_img.nnz() + f.ax_g.nnz() + f.ax_h.nnz()) * 7
        + (f.nf + f.nb) * 24
        + f.num_rots() * 24
        + f.num_lines() * 16
        + (f.l_flip.nnz() + f.l_f.nnz() + f.l_b.nnz()) * 8;
    let mut out: Vec<u8> = Vec::with_capacity(est);
    out.extend_from_slice(
        format!(
            "xdem 3 detectors {} observables {} gauge {} hidden {} tc {} rtc {} fwd {} bwd {}\n",
            f.d, f.o, f.r, f.m, f.tc, f.rtc, f.nf, f.nb
        )
        .as_bytes(),
    );
    let d = f.d as u32;
    for a in 0..f.num_axes() {
        out.extend_from_slice(b"axis Q");
        push_u(&mut out, a as u32);
        let par = f.parents(a);
        if !par.is_empty() {
            out.extend_from_slice(b" = Q");
            push_u(&mut out, par[0]);
            for &p in &par[1..] {
                out.extend_from_slice(b" ^ Q");
                push_u(&mut out, p);
            }
            out.push(b'\n');
            continue;
        }
        if f.ax_sign[a] != 0 {
            out.extend_from_slice(b" sign -");
        }
        let img = f.ax_img.row(a);
        if !img.is_empty() {
            out.extend_from_slice(b" img");
            for &c in img {
                out.push(b' ');
                if c < d {
                    out.push(b'D');
                    push_u(&mut out, c);
                } else {
                    out.push(b'L');
                    push_u(&mut out, c - d);
                }
            }
        }
        let g = f.ax_g.row(a);
        if !g.is_empty() {
            out.extend_from_slice(b" gauge");
            push_list(&mut out, b'g', g);
        }
        let h = f.ax_h.row(a);
        if !h.is_empty() {
            out.extend_from_slice(b" hidden");
            push_list(&mut out, b'h', h);
        }
        let (xf, xb) = (f.ax_xf[a], f.ax_xb[a]);
        if xf != NONE || xb != NONE {
            out.extend_from_slice(b" x");
            if xf != NONE {
                out.extend_from_slice(b" F");
                push_u(&mut out, xf);
                if xb != NONE {
                    out.extend_from_slice(b" ^");
                }
            }
            if xb != NONE {
                out.extend_from_slice(b" B");
                push_u(&mut out, xb);
            }
        }
        out.push(b'\n');
    }
    for (tag, defs) in [(b'F', &f.f_def), (b'B', &f.b_def)] {
        for (k, dfn) in defs.iter().enumerate() {
            if dfn[0] == NONE {
                continue;
            }
            out.push(tag);
            push_u(&mut out, k as u32);
            out.extend_from_slice(b" = ");
            out.push(tag);
            push_u(&mut out, dfn[0]);
            out.extend_from_slice(b" ^ ");
            out.push(tag);
            push_u(&mut out, dfn[1]);
            out.push(b'\n');
        }
    }
    for r in 0..f.num_rots() {
        out.extend_from_slice(if f.rot_neg[r] != 0 { b"rot -Q" } else { b"rot +Q" });
        push_u(&mut out, f.rot_axis[r]);
        out.extend_from_slice(b" if F");
        push_u(&mut out, f.rot_ctrl[r]);
        out.push(b'\n');
    }
    for i in 0..f.num_lines() {
        if f.line_ext[i] != NONE {
            out.extend_from_slice(b"input ");
            push_u(&mut out, f.line_ext[i]);
        } else {
            out.extend_from_slice(b"error(");
            out.extend_from_slice(format_prob(f.line_p[i]).as_bytes());
            out.push(b')');
        }
        for &c in f.l_flip.row(i) {
            out.push(b' ');
            if c < d {
                out.push(b'D');
                push_u(&mut out, c);
            } else {
                out.push(b'L');
                push_u(&mut out, c - d);
            }
        }
        push_list(&mut out, b'F', f.l_f.row(i));
        push_list(&mut out, b'B', f.l_b.row(i));
        out.push(b'\n');
    }
    out
}

pub fn emit_string(f: &FactoredXdem) -> String {
    // SAFETY-free: the emitter only writes ASCII.
    String::from_utf8(emit(f)).expect("xdem3 emitter writes ASCII")
}

struct Cur<'a> {
    s: &'a [u8],
    p: usize,
    line: usize,
}

fn perr<T>(line: usize, msg: impl AsRef<str>) -> Result<T> {
    Err(XtimError::XdemFile(format!("xdem3 line {line}: {}", msg.as_ref())))
}

impl<'a> Cur<'a> {
    #[inline(always)]
    fn skip_ws(&mut self) {
        while self.p < self.s.len() {
            let c = self.s[self.p];
            if c == b' ' || c == b'\t' || c == b'\r' {
                self.p += 1;
            } else {
                break;
            }
        }
    }
    #[inline(always)]
    fn at_eol(&mut self) -> bool {
        self.skip_ws();
        self.p >= self.s.len() || self.s[self.p] == b'\n'
    }
    #[inline(always)]
    fn peek(&self) -> u8 {
        if self.p < self.s.len() {
            self.s[self.p]
        } else {
            b'\n'
        }
    }
    /// Next whitespace-delimited token on the current line (empty at end of line).
    #[inline]
    fn tok(&mut self) -> &'a [u8] {
        self.skip_ws();
        let st = self.p;
        while self.p < self.s.len() {
            let c = self.s[self.p];
            if c == b' ' || c == b'\t' || c == b'\r' || c == b'\n' {
                break;
            }
            self.p += 1;
        }
        &self.s[st..self.p]
    }
    #[inline]
    fn uint(&mut self) -> Result<u32> {
        let st = self.p;
        let mut v: u64 = 0;
        while self.p < self.s.len() {
            let c = self.s[self.p];
            if c.is_ascii_digit() {
                v = v * 10 + (c - b'0') as u64;
                if v >= NONE as u64 {
                    return perr(self.line, "integer too large");
                }
                self.p += 1;
            } else {
                break;
            }
        }
        if self.p == st {
            return perr(self.line, "expected an unsigned integer");
        }
        Ok(v as u32)
    }
    /// `<tag><uint>` followed by a token boundary.
    #[inline]
    fn tagged(&mut self, tag: u8) -> Result<u32> {
        self.skip_ws();
        if self.peek() != tag {
            return perr(self.line, format!("expected '{}<index>'", tag as char));
        }
        self.p += 1;
        let v = self.uint()?;
        self.boundary()?;
        Ok(v)
    }
    #[inline]
    fn boundary(&mut self) -> Result<()> {
        let c = self.peek();
        if c == b' ' || c == b'\t' || c == b'\r' || c == b'\n' {
            Ok(())
        } else {
            perr(self.line, "malformed token")
        }
    }
    fn expect(&mut self, word: &[u8]) -> Result<()> {
        let t = self.tok();
        if t != word {
            return perr(
                self.line,
                format!(
                    "expected '{}', found '{}'",
                    String::from_utf8_lossy(word),
                    String::from_utf8_lossy(t)
                ),
            );
        }
        Ok(())
    }
    fn end_line(&mut self) -> Result<()> {
        if !self.at_eol() {
            return perr(self.line, "unexpected trailing tokens");
        }
        if self.p < self.s.len() {
            self.p += 1;
        }
        self.line += 1;
        Ok(())
    }
    fn skip_line(&mut self) {
        while self.p < self.s.len() && self.s[self.p] != b'\n' {
            self.p += 1;
        }
        if self.p < self.s.len() {
            self.p += 1;
        }
        self.line += 1;
    }
}

/// Sort a parsed target list and reject duplicates.
fn finish_list(v: &mut [u32], line: usize, what: &str) -> Result<()> {
    let mut sorted = true;
    for w in v.windows(2) {
        if w[0] >= w[1] {
            sorted = false;
            break;
        }
    }
    if sorted {
        return Ok(());
    }
    v.sort_unstable();
    for w in v.windows(2) {
        if w[0] == w[1] {
            return perr(line, format!("duplicate {what} target {}", w[0]));
        }
    }
    Ok(())
}

/// Parse `xdem 3` text (structure, bounds and duplicate checks only; see `validate` for §5).
pub fn parse(text: &[u8]) -> Result<FactoredXdem> {
    let mut c = Cur { s: text, p: 0, line: 1 };
    // Header.
    loop {
        if c.p >= c.s.len() {
            return perr(c.line, "missing 'xdem 3' header");
        }
        if c.at_eol() {
            c.end_line()?;
            continue;
        }
        if c.peek() == b'#' {
            c.skip_line();
            continue;
        }
        break;
    }
    c.expect(b"xdem")?;
    c.expect(b"3")?;
    let mut hdr = [0usize; 8];
    for (i, key) in [
        &b"detectors"[..],
        b"observables",
        b"gauge",
        b"hidden",
        b"tc",
        b"rtc",
        b"fwd",
        b"bwd",
    ]
    .iter()
    .enumerate()
    {
        c.expect(key)?;
        c.skip_ws();
        hdr[i] = c.uint()? as usize;
        c.boundary()?;
    }
    c.end_line()?;
    let [d, o, r, m, tc, rtc, nf, nb] = hdr;
    let max_n = text.len().saturating_add(16);
    if d.checked_add(o).map_or(true, |n| n >= NONE as usize) {
        return perr(1, "too many detectors + observables");
    }
    if r >= i32::MAX as usize || m >= i32::MAX as usize || r > max_n || m > max_n {
        return perr(1, "header gauge/hidden count exceeds input size");
    }
    if nf > max_n || nb > max_n {
        return perr(1, "header fwd/bwd count exceeds input size");
    }
    let mut f = FactoredXdem {
        d,
        o,
        r,
        m,
        tc,
        rtc,
        nf,
        nb,
        f_def: vec![[NONE, NONE]; nf],
        b_def: vec![[NONE, NONE]; nb],
        ..Default::default()
    };
    let (du, ou) = (d as u32, o as u32);
    let mut tmp_d: Vec<u32> = Vec::new();
    let mut tmp_l: Vec<u32> = Vec::new();
    let mut tmp_f: Vec<u32> = Vec::new();
    let mut tmp_b: Vec<u32> = Vec::new();
    let mut ext_seen: std::collections::HashSet<u32> = std::collections::HashSet::new();

    while c.p < c.s.len() {
        if c.at_eol() {
            c.end_line()?;
            continue;
        }
        let ln = c.line;
        match c.peek() {
            b'#' => {
                c.skip_line();
            }
            b'a' => {
                c.expect(b"axis")?;
                let a = c.tagged(b'Q')?;
                if a as usize != f.ax_par.len() {
                    return perr(ln, format!("axis Q{a} out of sequence (expected Q{})", f.ax_par.len()));
                }
                c.skip_ws();
                if c.peek() == b'=' {
                    c.p += 1;
                    c.boundary()?;
                    let mut par = [NONE; 3];
                    let mut n = 0usize;
                    loop {
                        let p = c.tagged(b'Q')?;
                        if n == 3 {
                            return perr(ln, "derived axis has more than 3 parents");
                        }
                        par[n] = p;
                        n += 1;
                        if c.at_eol() {
                            break;
                        }
                        c.expect(b"^")?;
                    }
                    if n < 2 {
                        return perr(ln, "derived axis needs 2 or 3 parents");
                    }
                    par[..n].sort_unstable();
                    for w in par[..n].windows(2) {
                        if w[0] == w[1] {
                            return perr(ln, "derived axis repeats a parent");
                        }
                    }
                    f.ax_par.push(par);
                    f.ax_sign.push(0);
                    f.ax_xf.push(NONE);
                    f.ax_xb.push(NONE);
                    f.ax_img.close_row();
                    f.ax_g.close_row();
                    f.ax_h.close_row();
                    c.end_line()?;
                    continue;
                }
                let mut sign = 0u8;
                let (mut xf, mut xb) = (NONE, NONE);
                let mut seen = 0u8;
                tmp_d.clear();
                tmp_l.clear();
                tmp_f.clear();
                tmp_b.clear();
                while !c.at_eol() {
                    let t = c.tok();
                    let (bit, name) = match t {
                        b"sign" => (1u8, "sign"),
                        b"img" => (2, "img"),
                        b"gauge" => (4, "gauge"),
                        b"hidden" => (8, "hidden"),
                        b"x" => (16, "x"),
                        _ => {
                            return perr(
                                ln,
                                format!("unknown axis field '{}'", String::from_utf8_lossy(t)),
                            )
                        }
                    };
                    if seen & bit != 0 {
                        return perr(ln, format!("axis field '{name}' repeated"));
                    }
                    seen |= bit;
                    match bit {
                        1 => {
                            c.expect(b"-")?;
                            sign = 1;
                        }
                        2 => {
                            loop {
                                c.skip_ws();
                                match c.peek() {
                                    b'D' => {
                                        let v = c.tagged(b'D')?;
                                        if v >= du {
                                            return perr(ln, format!("detector D{v} out of range"));
                                        }
                                        tmp_d.push(v);
                                    }
                                    b'L' => {
                                        let v = c.tagged(b'L')?;
                                        if v >= ou {
                                            return perr(ln, format!("observable L{v} out of range"));
                                        }
                                        tmp_d.push(du + v);
                                    }
                                    _ => break,
                                }
                            }
                            if tmp_d.is_empty() {
                                return perr(ln, "empty img list");
                            }
                            finish_list(&mut tmp_d, ln, "img")?;
                        }
                        4 => {
                            loop {
                                c.skip_ws();
                                // `gauge g3 g7` then possibly `hidden` (starts with 'h'): only 'g<digit>'.
                                if c.peek() == b'g'
                                    && c.p + 1 < c.s.len()
                                    && c.s[c.p + 1].is_ascii_digit()
                                {
                                    let v = c.tagged(b'g')?;
                                    if v as usize >= r {
                                        return perr(ln, format!("gauge g{v} out of range"));
                                    }
                                    tmp_l.push(v);
                                } else {
                                    break;
                                }
                            }
                            if tmp_l.is_empty() {
                                return perr(ln, "empty gauge list");
                            }
                            finish_list(&mut tmp_l, ln, "gauge")?;
                        }
                        8 => {
                            loop {
                                c.skip_ws();
                                if c.peek() == b'h'
                                    && c.p + 1 < c.s.len()
                                    && c.s[c.p + 1].is_ascii_digit()
                                {
                                    let v = c.tagged(b'h')?;
                                    if v as usize >= m {
                                        return perr(ln, format!("hidden h{v} out of range"));
                                    }
                                    tmp_f.push(v);
                                } else {
                                    break;
                                }
                            }
                            if tmp_f.is_empty() {
                                return perr(ln, "empty hidden list");
                            }
                            finish_list(&mut tmp_f, ln, "hidden")?;
                        }
                        _ => {
                            c.skip_ws();
                            match c.peek() {
                                b'F' => {
                                    xf = c.tagged(b'F')?;
                                    if xf as usize >= nf {
                                        return perr(ln, format!("x anchor F{xf} out of range"));
                                    }
                                    if !c.at_eol() && c.peek() == b'^' {
                                        c.expect(b"^")?;
                                        xb = c.tagged(b'B')?;
                                        if xb as usize >= nb {
                                            return perr(ln, format!("x anchor B{xb} out of range"));
                                        }
                                    }
                                }
                                b'B' => {
                                    xb = c.tagged(b'B')?;
                                    if xb as usize >= nb {
                                        return perr(ln, format!("x anchor B{xb} out of range"));
                                    }
                                    if !c.at_eol() && c.peek() == b'^' {
                                        c.expect(b"^")?;
                                        xf = c.tagged(b'F')?;
                                        if xf as usize >= nf {
                                            return perr(ln, format!("x anchor F{xf} out of range"));
                                        }
                                    }
                                }
                                _ => return perr(ln, "expected 'x F<p>', 'x B<q>' or 'x F<p> ^ B<q>'"),
                            }
                        }
                    }
                }
                f.ax_par.push([NONE; 3]);
                f.ax_sign.push(sign);
                f.ax_xf.push(xf);
                f.ax_xb.push(xb);
                f.ax_img.push_row(&tmp_d);
                f.ax_g.push_row(&tmp_l);
                f.ax_h.push_row(&tmp_f);
                c.end_line()?;
            }
            tag @ (b'F' | b'B') => {
                let dst = c.tagged(tag)?;
                c.expect(b"=")?;
                let a = c.tagged(tag)?;
                c.expect(b"^")?;
                let b = c.tagged(tag)?;
                c.end_line()?;
                let (n, defs) = if tag == b'F' { (nf, &mut f.f_def) } else { (nb, &mut f.b_def) };
                if dst as usize >= n {
                    return perr(ln, format!("{}{dst} out of range", tag as char));
                }
                if a == b {
                    return perr(ln, "parity equation repeats an operand");
                }
                if a >= dst || b >= dst {
                    return perr(ln, "parity equation operand must precede its destination");
                }
                if defs[dst as usize][0] != NONE {
                    return perr(ln, format!("{}{dst} defined twice", tag as char));
                }
                defs[dst as usize] = [a.min(b), a.max(b)];
            }
            b'r' => {
                c.expect(b"rot")?;
                c.skip_ws();
                let neg = match c.peek() {
                    b'+' => 0u8,
                    b'-' => 1u8,
                    _ => return perr(ln, "expected 'rot +Q<a>' or 'rot -Q<a>'"),
                };
                c.p += 1;
                let a = c.tagged(b'Q')?;
                c.expect(b"if")?;
                let k = c.tagged(b'F')?;
                c.end_line()?;
                if k as usize >= nf {
                    return perr(ln, format!("rot control F{k} out of range"));
                }
                f.rot_axis.push(a);
                f.rot_ctrl.push(k);
                f.rot_neg.push(neg);
            }
            b'i' | b'e' => {
                let is_input = c.peek() == b'i';
                if is_input {
                    c.expect(b"input")?;
                    c.skip_ws();
                    let e = c.uint()?;
                    c.boundary()?;
                    if e == NONE || (e as usize) > max_n {
                        return perr(ln, format!("input ext_id {e} out of bounds"));
                    }
                    if !ext_seen.insert(e) {
                        return perr(ln, format!("duplicate input ext_id {e}"));
                    }
                    f.line_ext.push(e);
                    f.line_p.push(0.0);
                } else {
                    let t = c.tok();
                    if t.len() < 8 || &t[..6] != b"error(" || t[t.len() - 1] != b')' {
                        return perr(ln, "expected 'error(<p>)'");
                    }
                    let ps = std::str::from_utf8(&t[6..t.len() - 1])
                        .map_err(|_| XtimError::XdemFile(format!("xdem3 line {ln}: bad probability")))?;
                    let p: f64 = ps
                        .parse()
                        .map_err(|_| XtimError::XdemFile(format!("xdem3 line {ln}: bad probability '{ps}'")))?;
                    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                        return perr(ln, format!("probability {ps} outside [0, 1]"));
                    }
                    f.line_ext.push(NONE);
                    f.line_p.push(p);
                }
                tmp_d.clear();
                tmp_f.clear();
                tmp_b.clear();
                while !c.at_eol() {
                    match c.peek() {
                        b'D' => {
                            let v = c.tagged(b'D')?;
                            if v >= du {
                                return perr(ln, format!("detector D{v} out of range"));
                            }
                            tmp_d.push(v);
                        }
                        b'L' => {
                            let v = c.tagged(b'L')?;
                            if v >= ou {
                                return perr(ln, format!("observable L{v} out of range"));
                            }
                            tmp_d.push(du + v);
                        }
                        b'F' => {
                            let v = c.tagged(b'F')?;
                            if v as usize >= nf {
                                return perr(ln, format!("F{v} out of range"));
                            }
                            tmp_f.push(v);
                        }
                        b'B' => {
                            let v = c.tagged(b'B')?;
                            if v as usize >= nb {
                                return perr(ln, format!("B{v} out of range"));
                            }
                            tmp_b.push(v);
                        }
                        _ => return perr(ln, "unknown line target (expected D/L/F/B)"),
                    }
                }
                finish_list(&mut tmp_d, ln, "D/L")?;
                finish_list(&mut tmp_f, ln, "F")?;
                finish_list(&mut tmp_b, ln, "B")?;
                f.l_flip.push_row(&tmp_d);
                f.l_f.push_row(&tmp_f);
                f.l_b.push_row(&tmp_b);
                c.end_line()?;
            }
            _ => {
                let t = c.tok();
                return perr(ln, format!("unknown record '{}'", String::from_utf8_lossy(t)));
            }
        }
    }
    // Cross-record bounds (records may appear in any order).
    let a_cnt = f.num_axes();
    for a in 0..a_cnt {
        for &p in f.parents(a) {
            if p as usize >= a_cnt {
                return perr(0, format!("axis Q{a}: parent Q{p} out of range"));
            }
            if f.ax_par[p as usize][0] != NONE {
                return perr(0, format!("axis Q{a}: parent Q{p} is itself derived"));
            }
        }
    }
    for r in 0..f.num_rots() {
        if f.rot_axis[r] as usize >= a_cnt {
            return perr(0, format!("rot {r}: axis Q{} out of range", f.rot_axis[r]));
        }
    }
    if f.tc > f.num_lines() {
        return perr(1, format!("tc {} exceeds the {} lines", f.tc, f.num_lines()));
    }
    if f.rtc > f.num_rots() {
        return perr(1, format!("rtc {} exceeds the {} rots", f.rtc, f.num_rots()));
    }
    Ok(f)
}

pub fn parse_str(text: &str) -> Result<FactoredXdem> {
    parse(text.as_bytes())
}

impl FactoredXdem {
    /// Canonical `xdem 3` text.
    pub fn to_text(&self) -> String {
        emit_string(self)
    }
    /// Parse `xdem 3` text.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(text: &str) -> Result<Self> {
        parse(text.as_bytes())
    }
}

#[allow(dead_code)]
fn _csr_is_used(_: &Csr) {}
