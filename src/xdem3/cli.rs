//! Standardized `xtim-xdem` `xdem 3` subcommands.

use std::time::Instant;

use super::compile::{compile_stim_to_xdem3, CompileV3Options};
use super::peak_rss_mb;

pub const COMMANDS: [&str; 3] = ["validate-v3", "causal-bench-v3", "lower-v1"];

pub fn is_v3_command(cmd: &str) -> bool {
    COMMANDS.contains(&cmd)
}

pub const USAGE: &str = "  xtim-xdem validate-v3 <in.xdem3|in.xdem3b> [--flat] [--r2b]\n  \
xtim-xdem causal-bench-v3 <in.stim> --shots <N> --toggles <K> [--seed <S>]\n  \
xtim-xdem lower-v1 <in.xdem3|in.xdem3b> --out <out.xdem1>";

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

struct Args<'a> {
    pos: Vec<&'a str>,
    kv: Vec<(&'a str, Option<&'a str>)>,
}

/// Parse `args` given the flags that take a value and the boolean flags.
fn parse_args<'a>(args: &'a [String], valued: &[&str], flags: &[&str]) -> Result<Args<'a>, String> {
    let mut out = Args { pos: Vec::new(), kv: Vec::new() };
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if valued.contains(&a) {
            i += 1;
            let v = args.get(i).ok_or_else(|| format!("missing value for {a}"))?;
            out.kv.push((a, Some(v.as_str())));
        } else if flags.contains(&a) {
            out.kv.push((a, None));
        } else if a.starts_with("--") {
            return Err(format!("unknown option {a}"));
        } else {
            out.pos.push(a);
        }
        i += 1;
    }
    Ok(out)
}

impl<'a> Args<'a> {
    fn val(&self, k: &str) -> Option<&'a str> {
        self.kv.iter().rev().find(|(a, _)| *a == k).and_then(|(_, v)| *v)
    }
    fn flag(&self, k: &str) -> bool {
        self.kv.iter().any(|(a, _)| *a == k)
    }
    fn num<T: std::str::FromStr>(&self, k: &str) -> Result<Option<T>, String> {
        match self.val(k) {
            None => Ok(None),
            Some(v) => v.parse::<T>().map(Some).map_err(|_| format!("bad value for {k}: {v}")),
        }
    }
}

/// Run a v3 subcommand; returns the process exit code.
pub fn run(cmd: &str, args: &[String]) -> i32 {
    let res = match cmd {
        "validate-v3" => cmd_validate(args),
        "lower-v1" => cmd_lower(args),
        "causal-bench-v3" => cmd_causal(args),
        _ => Err(format!("unknown command {cmd}")),
    };
    match res {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("xtim-xdem {cmd}: {e}");
            1
        }
    }
}

fn read_text(path: &str) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("failed to read {path}: {e}"))
}

fn load_any_model(path: &str) -> Result<super::FactoredXdem, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("failed to read {path}: {e}"))?;
    Ok(super::bin::load_any(&bytes).map_err(|e| e.to_string())?.0)
}

fn cmd_validate(args: &[String]) -> Result<(), String> {
    let a = parse_args(args, &[], &["--flat", "--r2b"])?;
    let [inp] = a.pos[..] else {
        return Err(format!("expected one input file\nUsage:\n{USAGE}"));
    };
    let f = load_any_model(inp)?;
    let t0 = Instant::now();
    super::validate::validate(&f, a.flag("--flat"), a.flag("--r2b")).map_err(|e| e.to_string())?;
    println!(
        "VALIDATE_V3 ok=1 D={} O={} A={} lines={} rots={} validate_ms={:.3}",
        f.d,
        f.o,
        f.num_axes(),
        f.num_lines(),
        f.num_rots(),
        ms(t0)
    );
    Ok(())
}

fn cmd_lower(args: &[String]) -> Result<(), String> {
    let a = parse_args(args, &["--out"], &["--no-verify"])?;
    let [inp] = a.pos[..] else {
        return Err(format!("expected one input file\nUsage:\n{USAGE}"));
    };
    let out = a.val("--out").ok_or("missing --out")?;
    let f = load_any_model(inp)?;
    let t0 = Instant::now();
    let file = std::fs::File::create(out).map_err(|e| format!("failed to create {out}: {e}"))?;
    let mut w = std::io::BufWriter::with_capacity(1 << 20, file);
    let (lines, axes) = super::lower::lower_to_v1_text(&f, &mut w).map_err(|e| e.to_string())?;
    std::io::Write::flush(&mut w).map_err(|e| format!("failed to write {out}: {e}"))?;
    drop(w);
    let lower_ms = ms(t0);
    if !a.flag("--no-verify") {
        let text = read_text(out)?;
        let v1 = crate::xdem::parse(&text).map_err(|e| format!("lowered xdem 1 does not parse: {e}"))?;
        if v1.num_lines() != lines || v1.axes.len() != axes {
            return Err("lowered xdem 1 parsed with a different shape".into());
        }
    }
    println!("LOWER_V1 lines={lines} axes={axes} lower_ms={lower_ms:.3}");
    Ok(())
}

fn cmd_causal(args: &[String]) -> Result<(), String> {
    use super::causal::CausalModelV3;
    use crate::rng;
    let a = parse_args(args, &["--shots", "--toggles", "--seed"], &["--check"])?;
    let [inp] = a.pos[..] else {
        return Err(format!("expected one input file\nUsage:\n{USAGE}"));
    };
    let shots: usize = a.num("--shots")?.ok_or("missing --shots")?;
    let toggles: usize = a.num("--toggles")?.ok_or("missing --toggles")?;
    let seed: u64 = a.num("--seed")?.unwrap_or(42);
    let text = read_text(inp)?;
    let t0 = Instant::now();
    let c = compile_stim_to_xdem3(&text, CompileV3Options { handles: true, ..Default::default() })
        .map_err(|e| e.to_string())?;
    let compile_ms = ms(t0);
    drop(text);
    let t1 = Instant::now();
    let num_handles = c.num_handles;
    let model = CausalModelV3::new(c.model);
    let (d, o) = (model.f.d, model.f.o);
    // Non-trivial handles sorted by earliest affected column (descending).
    let early = model.earliest_cols(&model.handles);
    let mut hs: Vec<(u32, u32)> = early
        .iter()
        .enumerate()
        .filter(|(_, &e)| e != super::NONE)
        .map(|(h, &e)| (e, h as u32))
        .collect();
    hs.sort_unstable_by(|x, y| y.cmp(x));
    let bounds: Vec<usize> = (0..=8).map(|b| b * d / 8).collect();
    // eligible[b] = number of handles (prefix of `hs`) whose earliest column is >= block start.
    let eligible: Vec<usize> =
        (0..8).map(|b| hs.partition_point(|&(e, _)| e as usize >= bounds[b])).collect();
    let mut shot = model.shot(&[], 0);
    let init_ms = ms(t1);
    let per_block = toggles / 8;
    let mut stamp = vec![u32::MAX; model.handles.len()];
    let mut noise: Vec<u32> = Vec::new();
    let mut pick: Vec<u32> = Vec::new();
    let (mut toggles_done, mut rebuilds, mut det_ones, mut obs_ones) = (0u64, 0u64, 0u64, 0u64);
    let mut toggle_ns = 0u128;
    let t2 = Instant::now();
    for s in 0..shots {
        let mut npos = rng::block_pos(seed, rng::TAG_NOISE, s as u64);
        let mut ppos = rng::block_pos(seed ^ 0x48_414E_444C, rng::TAG_NOISE, s as u64);
        model.sample_noise(&mut npos, &mut noise);
        shot.restart(&noise, rng::block_pos(seed, rng::TAG_COIN, s as u64));
        for b in 0..8 {
            pick.clear();
            let n_el = eligible[b];
            if n_el > 0 && per_block > 0 {
                let mut tries = 0usize;
                while pick.len() < per_block && tries < 4 * per_block + 16 {
                    tries += 1;
                    let h = hs[(rng::next_word(&mut ppos) % n_el as u64) as usize].1;
                    if stamp[h as usize] != s as u32 {
                        stamp[h as usize] = s as u32;
                        pick.push(h);
                    }
                }
                if pick.len() < per_block {
                    for &(_, h) in &hs[..n_el] {
                        if pick.len() >= per_block {
                            break;
                        }
                        if stamp[h as usize] != s as u32 {
                            stamp[h as usize] = s as u32;
                            pick.push(h);
                        }
                    }
                }
            }
            let tt = Instant::now();
            shot.fire(&pick).map_err(|e| e.to_string())?;
            toggle_ns += tt.elapsed().as_nanos();
            toggles_done += pick.len() as u64;
            shot.advance(bounds[b + 1]).map_err(|e| e.to_string())?;
        }
        shot.finish().map_err(|e| e.to_string())?;
        if a.flag("--check") {
            shot.check_against_law().map_err(|e| e.to_string())?;
        }
        rebuilds += shot.rebuilds() as u64;
        let rv = shot.revealed();
        for j in 0..d + o {
            if (rv[j >> 6] >> (j & 63)) & 1 != 0 {
                if j < d {
                    det_ones += 1;
                } else {
                    obs_ones += 1;
                }
            }
        }
    }
    let run_ms = ms(t2);
    println!(
        "CAUSAL_V3 shots={} handles={} toggles_done={} compile_ms={:.3} init_ms={:.3} run_ms={:.3} us_per_shot={:.3} us_per_toggle={:.4} rebuilds={} det_ones={} obs_ones={} peak_rss_mb={:.1}",
        shots,
        num_handles,
        toggles_done,
        compile_ms,
        init_ms,
        run_ms,
        run_ms * 1e3 / shots.max(1) as f64,
        if toggles_done == 0 { 0.0 } else { toggle_ns as f64 / 1e3 / toggles_done as f64 },
        rebuilds,
        det_ones,
        obs_ones,
        peak_rss_mb()
    );
    Ok(())
}
