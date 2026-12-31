//! Counter-based SplitMix64 keyed RNG matching `qeccore/keyed_rng.hpp` bit for bit.

pub const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
pub const BLOCK_SHOTS: usize = 1024;

/// Stream tags matching `qeccore::xdem::kTagNoise` and `kTagCoin`.
pub const TAG_NOISE: u64 = 0x6463_4E6F_6973_6501;
pub const TAG_COIN: u64 = 0x6463_436F_696E_0002;

/// Stafford's Mix13 SplitMix64 finalizer.
#[inline(always)]
pub fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline(always)]
pub fn stream_key(seed: u64, tag: u64) -> u64 {
    mix(seed ^ mix(tag))
}

#[inline(always)]
pub fn block_pos(seed: u64, tag: u64, block: u64) -> u64 {
    mix(stream_key(seed, tag) ^ mix(block))
}

/// Draw uniform in (0, 1] with 53 random bits, matching `walk_chains`'s `u()`.
#[inline(always)]
pub fn next_u01_open0(pos: &mut u64) -> f64 {
    *pos = pos.wrapping_add(GAMMA);
    (((mix(*pos) >> 11) + 1) as f64) * f64::from_bits(0x3CA0_0000_0000_0000) // 2^-53
}

/// Draw next 64-bit word from sequential block stream.
#[inline(always)]
pub fn next_word(pos: &mut u64) -> u64 {
    *pos = pos.wrapping_add(GAMMA);
    mix(*pos)
}

const LN_INV_C: [f64; 128] = [
    1.0, 0.9884169884169884, 0.9808429118773946, 0.973384030418251,
    0.9660377358490566, 0.9588014981273408, 0.9516728624535316, 0.9446494464944649,
    0.9377289377289377, 0.9309090909090909, 0.924187725631769, 0.9175627240143369,
    0.9110320284697508, 0.9045936395759717, 0.8982456140350877, 0.89198606271777,
    0.8858131487889274, 0.8797250859106529, 0.8737201365187713, 0.8677966101694915,
    0.8619528619528619, 0.8561872909698997, 0.8504983388704319, 0.8448844884488449,
    0.839344262295082, 0.8338762214983714, 0.8284789644012945, 0.8231511254019293,
    0.8178913738019169, 0.8126984126984127, 0.807570977917981, 0.8025078369905956,
    0.7975077881619937, 0.7925696594427245, 0.7876923076923077, 0.7828746177370031,
    0.7781155015197568, 0.7734138972809668, 0.7687687687687688, 0.764179104477612,
    0.7596439169139466, 0.7551622418879056, 0.750733137829912, 0.7463556851311953,
    0.7420289855072464, 0.7377521613832853, 0.7335243553008596, 0.7293447293447294,
    0.7252124645892352, 0.7211267605633803, 0.7170868347338936, 0.713091922005571,
    0.7091412742382271, 0.7052341597796143, 0.7013698630136986, 0.6975476839237057,
    0.6937669376693767, 0.6900269541778976, 0.6863270777479893, 0.6826666666666666,
    0.6790450928381963, 0.6754617414248021, 0.6719160104986877, 0.6684073107049608,
    0.6649350649350649, 0.661498708010336, 0.6580976863753213, 0.6547314578005116,
    0.6513994910941476, 0.6481012658227848, 0.6448362720403022, 0.6416040100250626,
    0.6384039900249376, 0.6352357320099256, 0.6320987654320988, 0.628992628992629,
    0.6259168704156479, 0.6228710462287105, 0.6198547215496368, 0.6168674698795181,
    0.6139088729016786, 0.6109785202863962, 0.6080760095011877, 0.6052009456264775,
    0.6023529411764705, 0.5995316159250585, 0.5967365967365967, 0.5939675174013921,
    0.5912240184757506, 0.5885057471264368, 0.585812356979405, 0.5831435079726651,
    0.5804988662131519, 0.5778781038374717, 0.5752808988764045, 0.5727069351230425,
    0.5701559020044543, 0.5676274944567627, 0.565121412803532, 0.5626373626373626,
    0.5601750547045952, 0.5577342047930284, 0.5553145336225597, 0.5529157667386609,
    0.5505376344086022, 0.5481798715203426, 0.5458422174840085, 0.5435244161358811,
    0.5412262156448203, 0.5389473684210526, 0.5366876310272537, 0.534446764091858,
    0.5322245322245323, 0.5300207039337475, 0.5278350515463918, 0.5256673511293635,
    0.523517382413088, 0.5213849287169042, 0.5192697768762677, 0.5171717171717172,
    0.5150905432595574, 0.5130260521042084, 0.5109780439121756, 0.5089463220675944,
    0.5069306930693069, 0.504930966469428, 0.5029469548133595, 0.5,
];

const LN_LOG_C: [f64; 128] = [
    0.0, 0.011650617219975274, 0.019342962843130935, 0.026976587698202076,
    0.034552381506659735, 0.04207121392068706, 0.04953393512227663, 0.056941376400138424,
    0.06429435070539725, 0.07159365318700882, 0.07884006170777602, 0.08603433734180316,
    0.0931772248541833, 0.10026945316367515, 0.10731173578908805, 0.11430477128005863,
    0.12124924363286968, 0.12814582269193003, 0.13499516453750482, 0.14179791186025734,
    0.14855469432313714, 0.15526612891112396, 0.16193282026931324, 0.16855536102980667,
    0.17513433212784915, 0.18167030310763468, 0.188163832418183, 0.19461546769967167,
    0.20102574606059073, 0.2073951943460706, 0.21372432939771813, 0.2200136583052821,
    0.22626367865045338, 0.23247487874309405, 0.238647737850175, 0.24478272641769092,
    0.25088030628580943, 0.2569409308975004, 0.26296504550088134, 0.26895308734550394,
    0.2749054858727992, 0.2808226629008878, 0.2867050328039543, 0.29255300268637746,
    0.2983669725517973, 0.3041473354672967, 0.3098944777228647, 0.31560877898630335,
    0.3212906124537343, 0.32694034499585334, 0.3325583373000766, 0.3381449440087164,
    0.34370051385331846, 0.34922538978528833, 0.35471990910292905, 0.3601844035750078,
    0.3656191995609647, 0.3710246181278727, 0.3764009751642531, 0.38174858149084834,
    0.3870677429684483, 0.3923587606028639, 0.39762193064713847, 0.40285754470108354,
    0.4080658898082217, 0.4132472485502193, 0.4184018991388838, 0.4235301155058033,
    0.4286321673896988, 0.4337083204215594, 0.43875883620762796, 0.443783972410301,
    0.4487839828270067, 0.4537591174671205, 0.4587096226269767, 0.4636357409630325,
    0.46853771156323926, 0.4734157700166721, 0.47827014848147026, 0.4831010757511358,
    0.487908777319239, 0.49269347544257525, 0.49745538920281895, 0.5021947345667155,
    0.5069117244448543, 0.5116065687490621, 0.5162794744484545, 0.5209306456241853,
    0.5255602835229274, 0.5301685866091216, 0.5347557506160276, 0.5393219685956089,
    0.5438674309672835, 0.5483923255655732, 0.5528968376866777, 0.5573811501340064,
    0.5618454432626918, 0.5662898950231159, 0.5707146810034716, 0.575119974471388,
    0.5795059464146423, 0.5838727655809827, 0.5882205985170861, 0.5925496096066716,
    0.5968599611077938, 0.6011518131893349, 0.6054253239667169, 0.6096806495368553,
    0.6139179440123705, 0.6181373595550788, 0.6223390464087788, 0.6265231529313527,
    0.6306898256261987, 0.6348392091730102, 0.6389714464579207, 0.6430866786030273,
    0.6471850449953096, 0.6512666833149581, 0.6553317295631277, 0.6593803180891278,
    0.6634125816170663, 0.6674286512719562, 0.6714286566053024, 0.6754127256201767,
    0.6793809847957973, 0.6833335591116206, 0.6872705720709603, 0.6931471805599453,
];

/// Division-free, branchless inlined `ln(u)` on normal `u in [2^-53, 1.0]` with relative error
/// `< 4e-14` everywhere (128-entry LUT + degree-5 poly, exact cancellation at `u -> 1.0`).
#[inline(always)]
pub fn fast_ln_u01(u: f64) -> f64 {
    let bits = u.to_bits();
    let e = ((bits >> 52) as i64) - 1023;
    let k = ((bits >> 45) & 127) as usize;
    let m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    // SAFETY: k is masked to 0..128.
    let (inv_c, log_c) = unsafe { (*LN_INV_C.get_unchecked(k), *LN_LOG_C.get_unchecked(k)) };
    let t = m.mul_add(inv_c, -1.0);
    let t2 = t * t;
    let p01 = (-0.5_f64).mul_add(t, 1.0);
    let p23 = (-0.25_f64).mul_add(t, 1.0 / 3.0);
    let p24 = (0.2_f64).mul_add(t2, p23);
    let ln_1pt = t * p24.mul_add(t2, p01);
    (e as f64).mul_add(core::f64::consts::LN_2, log_c) + ln_1pt
}

/// Fused integer-to-`ln(w * 2^-53)` for `w in 1..=2^53`, avoiding the GPR -> FP -> GPR -> FP roundtrip.
#[inline(always)]
pub fn fast_ln_raw(w: u64) -> f64 {
    if w >= (1u64 << 53) {
        return 0.0;
    }
    let lz = w.leading_zeros();
    let e = 10 - (lz as i64);
    let norm = w << (lz - 11);
    let k = ((norm >> 45) & 127) as usize;
    let m = f64::from_bits((norm & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    // SAFETY: k is masked to 0..128.
    let (inv_c, log_c) = unsafe { (*LN_INV_C.get_unchecked(k), *LN_LOG_C.get_unchecked(k)) };
    let t = m.mul_add(inv_c, -1.0);
    let t2 = t * t;
    let p01 = (-0.5_f64).mul_add(t, 1.0);
    let p23 = (-0.25_f64).mul_add(t, 1.0 / 3.0);
    let p24 = (0.2_f64).mul_add(t2, p23);
    let ln_1pt = t * p24.mul_add(t2, p01);
    (e as f64).mul_add(core::f64::consts::LN_2, log_c) + ln_1pt
}

#[cold]
#[inline(never)]
fn exact_geom_skip_cold(u: f64, lp: f64) -> f64 {
    (u.ln() / lp).floor()
}

/// Bit-for-bit exact geometric skip from raw `w = (mix(pos) >> 11) + 1 in 1..=2^53`, with
/// `w_zero` threshold short-circuiting `g == 0` in 1 integer compare.
#[inline(always)]
pub fn fast_geom_skip_raw(w: u64, inv_lp: f64, lp: f64, limit: f64, w_zero: u64) -> f64 {
    if w >= w_zero {
        return 0.0;
    }
    let g_est = fast_ln_raw(w) * inv_lp;
    let tol = 1e-11_f64.mul_add(g_est, 1e-11_f64);
    if g_est >= limit + tol {
        return limit;
    }
    let f = g_est.floor();
    let frac = g_est - f;
    if frac > tol && (1.0 - frac) > tol {
        return f;
    }
    let u = (w as f64) * f64::from_bits(0x3CA0_0000_0000_0000);
    exact_geom_skip_cold(u, lp)
}

/// Precompute conservative bit-exact integer thresholds `(w_skip, w_zero)` for `w = (mix(pos) >> 11) + 1`:
/// - `w <= w_skip` strictly guarantees `((w * 2^-53).ln() / lp).floor() >= s_total`
/// - `w >= w_zero` strictly guarantees `((w * 2^-53).ln() / lp).floor() == 0.0`
pub fn geom_thresholds(p: f64, lp: f64, s_total: u64) -> (u64, u64) {
    const TWO_53: f64 = 9_007_199_254_740_992.0; // 2^53
    const TWO_M53: f64 = f64::from_bits(0x3CA0_0000_0000_0000);
    let max_w: u64 = 1u64 << 53;

    let w_skip_f = ((s_total as f64 + 1e-6) * lp).exp() * TWO_53;
    let mut w_skip = if !w_skip_f.is_finite() || w_skip_f < 1.0 {
        0u64
    } else if w_skip_f >= (max_w - 1) as f64 {
        max_w - 1
    } else {
        w_skip_f.floor() as u64
    };
    while w_skip > 0 && (((w_skip as f64) * TWO_M53).ln() / lp).floor() < s_total as f64 {
        w_skip -= 1;
    }

    let w_zero_f = ((1.0 - p) * TWO_53).ceil();
    let mut w_zero = if !w_zero_f.is_finite() || w_zero_f <= 1.0 {
        1u64
    } else if w_zero_f >= max_w as f64 {
        max_w
    } else {
        (w_zero_f as u64).saturating_add(1).min(max_w)
    };
    while w_zero < max_w && (((w_zero as f64) * TWO_M53).ln() / lp).floor() != 0.0 {
        w_zero += 1;
    }
    (w_skip, w_zero)
}

/// Bit-for-bit exact geometric skip matching `(u.ln() / lp).floor()` whenever `< limit`,
/// or returning `>= limit` whenever `(u.ln() / lp).floor() >= limit`.
/// Uses division-free `fast_ln_u01(u) * inv_lp` on >99.999% of draws and falls back to exact
/// `(u.ln() / lp).floor()` only within `1e-11 * (1 + g)` of an integer boundary.
#[inline(always)]
pub fn fast_geom_skip(u: f64, inv_lp: f64, lp: f64, limit: f64) -> f64 {
    let g_est = fast_ln_u01(u) * inv_lp;
    let tol = 1e-11_f64.mul_add(g_est, 1e-11_f64);
    if g_est >= limit + tol {
        return limit;
    }
    let f = g_est.floor();
    let frac = g_est - f;
    if frac > tol && (1.0 - frac) > tol {
        return f;
    }
    exact_geom_skip_cold(u, lp)
}

/// Fast non-cryptographic hasher backed by SplitMix64 mixing (zero external dependencies).
/// Intended strictly for internal trusted keys (`Sig`, axis tuples, integer IDs).
#[derive(Default, Clone)]
pub(crate) struct MixHasher {
    state: u64,
}

impl std::hash::Hasher for MixHasher {
    #[inline(always)]
    fn write(&mut self, mut bytes: &[u8]) {
        const K: u64 = 0x517C_C1B7_2722_0A95;
        let mut h = self.state;
        while bytes.len() >= 8 {
            let v = u64::from_ne_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            h = (h.rotate_left(5) ^ v).wrapping_mul(K);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let v = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as u64;
            h = (h.rotate_left(5) ^ v).wrapping_mul(K);
            bytes = &bytes[4..];
        }
        for &b in bytes {
            h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(K);
        }
        self.state = h;
    }

    #[inline(always)]
    fn write_u8(&mut self, i: u8) {
        self.state = (self.state.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517C_C1B7_2722_0A95);
    }

    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        self.state = (self.state.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517C_C1B7_2722_0A95);
    }

    #[inline(always)]
    fn write_i32(&mut self, i: i32) {
        self.state =
            (self.state.rotate_left(5) ^ (i as u32 as u64)).wrapping_mul(0x517C_C1B7_2722_0A95);
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.state = (self.state.rotate_left(5) ^ i).wrapping_mul(0x517C_C1B7_2722_0A95);
    }

    #[inline(always)]
    fn write_usize(&mut self, i: usize) {
        self.state = (self.state.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517C_C1B7_2722_0A95);
    }

    #[inline(always)]
    fn finish(&self) -> u64 {
        mix(self.state)
    }
}

#[derive(Default, Clone, Copy)]
pub(crate) struct MixBuildHasher;

impl std::hash::BuildHasher for MixBuildHasher {
    type Hasher = MixHasher;
    #[inline(always)]
    fn build_hasher(&self) -> MixHasher {
        MixHasher { state: 0 }
    }
}

pub(crate) type MixHashMap<K, V> = std::collections::HashMap<K, V, MixBuildHasher>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_pow_minus_53_exact() {
        assert_eq!(f64::from_bits(0x3CA0_0000_0000_0000), 2.0f64.powi(-53));
    }

    #[test]
    fn u01_range() {
        let mut pos = block_pos(7, TAG_NOISE, 0);
        for _ in 0..1024 {
            let u = next_u01_open0(&mut pos);
            assert!(u > 0.0 && u <= 1.0);
        }
    }

    #[test]
    fn fast_geom_skip_exact_parity() {
        let ps = [1e-7_f64, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 0.99];
        let mut pos = block_pos(12345, TAG_NOISE, 99);
        let limits = [1024.0_f64, 65536.0, 1_000_000.0];
        for &p in &ps {
            let lp = (-p).ln_1p();
            let inv_lp = 1.0 / lp;
            // Edge cases including exact 1.0, 1 - 2^-53, 0.5, 2^-53
            let edges = [
                1.0_f64,
                1.0 - f64::from_bits(0x3CA0_0000_0000_0000),
                1.0 - 2.0 * f64::from_bits(0x3CA0_0000_0000_0000),
                0.984375,
                0.5,
                f64::from_bits(0x3CA0_0000_0000_0000),
            ];
            for &u in &edges {
                let exact = (u.ln() / lp).floor();
                for &lim in &limits {
                    let got = fast_geom_skip(u, inv_lp, lp, lim);
                    if exact < lim {
                        assert_eq!(got, exact, "edge mismatch p={p} u={u} lim={lim}");
                    } else {
                        assert!(!(got < lim), "edge limit mismatch p={p} u={u} lim={lim}");
                    }
                }
            }
            let (w_skip, w_zero) = geom_thresholds(p, lp, 65536);
            for _ in 0..25_000 {
                pos = pos.wrapping_add(GAMMA);
                let w = (mix(pos) >> 11) + 1;
                let u = (w as f64) * f64::from_bits(0x3CA0_0000_0000_0000);
                let exact = (u.ln() / lp).floor();
                let lim = 65536.0;
                if w <= w_skip {
                    assert!(!(exact < lim), "w_skip violated p={p} w={w} exact={exact}");
                }
                let got = fast_geom_skip(u, inv_lp, lp, lim);
                let got_raw = fast_geom_skip_raw(w, inv_lp, lp, lim, w_zero);
                if exact < lim {
                    assert_eq!(got, exact, "mismatch p={p} u={u}");
                    assert_eq!(got_raw, exact, "raw mismatch p={p} w={w}");
                } else {
                    assert!(!(got < lim), "limit mismatch p={p} u={u}");
                    assert!(!(got_raw < lim), "raw limit mismatch p={p} w={w}");
                }
            }
        }
    }
}
