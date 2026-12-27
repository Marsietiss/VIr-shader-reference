//! The level of detail of a sample, bit for bit as gfx1036 finds it (measured with `image_get_lod`,
//! `chip/lodm.py`; that the console's chip does the same is not proven).
//!
//! A step is what a coordinate changes by from a quad's first lane to the one right of it, and to the one
//! below. Levels are in 256ths.

/// What a view says of its levels: the first and the last one, and the least level it lets be read, in
/// 256ths, all counted from the image's largest.
pub(super) struct Levels {
    pub first: u32,
    pub last: u32,
    pub least: u32,
}

impl Levels {
    pub fn of(d: &[u32]) -> Levels {
        Levels { first: d[3] >> 12 & 15, last: d[3] >> 16 & 15, least: d[1] >> 8 & 0xfff }
    }
}

/// What a sampler says of levels.
pub(super) struct Pick {
    bias: i32,
    min: i32,
    max: i32,
    /// 0 takes the first level, 1 the nearest one, 2 goes between two.
    mip: u32,
    /// The logarithm of the longest footprint's ratio, `None` without anisotropy.
    ratio: Option<u32>,
}

impl Pick {
    pub fn of(d: &[u32]) -> Pick {
        let long = |shift: u32| d[2] >> shift & 3 >= 2;
        Pick {
            bias: (d[2] << 18) as i32 >> 18,
            min: (d[1] & 0xfff) as i32,
            max: (d[1] >> 12 & 0xfff) as i32,
            mip: d[2] >> 26 & 3,
            ratio: (long(20) || long(22)).then(|| d[0] >> 9 & 7),
        }
    }

    /// The level before any limit, by the steps; `None` for a footprint of no size (it takes no bias).
    /// `size`: the image's largest level's. A solid image (3-D) knows no anisotropy.
    pub fn raw(&self, steps: [[f32; 3]; 2], size: [u32; 3], solid: bool, levels: &Levels) -> Option<i32> {
        let f = Footprint::of(steps, size, solid);
        let level = match self.ratio.filter(|_| !solid) {
            None => log2(f.long, f.exponent)?,
            // (a ratio the field does not name holds nothing back)
            Some(r) => {
                let held = |s| log2(s, f.exponent).map_or(-64 << 8, |l| l.clamp(-64 << 8, (64 << 8) - 1));
                held(f.short).max(held(f.long) - (if r <= 4 { r as i32 } else { 0 } << 8))
            }
        };
        Some(level + self.bias - (levels.first << 8) as i32)
    }

    /// A level the program names, to the nearest 256th, a half to the even one (gfx1036, viewcases.py levels).
    pub fn near(&self, level: f32) -> i32 {
        (f64::from(level) * 256.0).round_ties_even() as i32
    }

    /// The same as the level before any limit.
    pub fn asked(&self, level: f32) -> Option<i32> {
        Some(self.near(level) + self.bias)
    }

    /// The level the sample reads, counted from the view's first; `None` where the view has none to read.
    pub fn limited(&self, raw: i32, levels: &Levels) -> Option<i32> {
        self.read(self.held(raw), levels)
    }

    /// The level under the sampler's own limits; the least one wins over the most.
    pub fn held(&self, raw: i32) -> i32 {
        raw.min(self.max).max(self.min)
    }

    /// The level read of one so held, by what the view has.
    pub fn read(&self, held: i32, levels: &Levels) -> Option<i32> {
        if levels.least > levels.last << 8 {
            return None;
        }
        let least = levels.least as i32 - (levels.first << 8) as i32;
        let last = (levels.last as i32 - levels.first as i32) << 8;
        Some(match self.mip {
            0 => (least >> 8 << 8).min(last).max(0),
            m => {
                let level = held.max(least).min(last).max(0);
                if m == 2 { level } else { level + 128 >> 8 << 8 }
            }
        })
    }
}

/// A texel footprint's long and short half axes; 2048 is 2^`exponent` texels.
struct Footprint {
    long: i64,
    short: i64,
    exponent: i32,
}

/// The exponent of an axis along which nothing changes.
const STILL: i32 = -9999;

impl Footprint {
    fn of(steps: [[f32; 3]; 2], size: [u32; 3], solid: bool) -> Footprint {
        let axes: [_; 3] = std::array::from_fn(|k| if k < 2 || solid { axis([steps[0][k], steps[1][k]], size[k]) } else { ([0; 2], STILL) });
        let exponent = axes.iter().map(|a| a.1).fold(STILL, i32::max);
        let [x, y, z] = axes.map(|(v, e)| v.map(|v| halves_up(v, (exponent - e).min(40) as u32)));
        if solid {
            let [a, b] = [0, 1].map(|k| length(length(x[k], y[k]), z[k]));
            return Footprint { long: a.max(b).min(4095), short: 0, exponent };
        }
        // The long axis of the ellipse is half the sum of two lengths, the short one half their difference.
        let p = length(x[0] + y[1], x[1] - y[0]);
        let q = length(x[0] - y[1], x[1] + y[0]);
        Footprint { long: p + q >> 1, short: (p - q >> 1).abs(), exponent }
    }
}

fn halves_up(v: i64, shift: u32) -> i64 {
    if shift == 0 { v } else { v + (1 << (shift - 1)) >> shift }
}

/// A coordinate's two steps times the image's size, on one exponent: 11 bits each (halves away from zero,
/// never 2048), times the size's first 11 bits as 1 to 2.
fn axis(steps: [f32; 2], size: u32) -> ([i64; 2], i32) {
    let parts = steps.map(|v| {
        let b = v.to_bits();
        let (e, m) = ((b >> 23 & 0xff) as i32, i64::from(b & 0x7f_ffff));
        match e {
            0 => None,
            // (an infinity is the largest number one exponent up, what is no number does not change)
            255 => (m == 0).then_some((0xff_ffff, 129, b >> 31)),
            _ => Some((m | 1 << 23, e - 126, b >> 31)),
        }
    });
    let Some(e) = parts.iter().flatten().map(|p| p.1).max() else { return ([0; 2], STILL) };
    let bits = 32 - size.leading_zeros() as i32;
    let size = if bits > 11 { size >> (bits - 11) } else { size << (11 - bits) };
    let on = |p: Option<(i64, i32, u32)>| {
        let Some((m, own, minus)) = p else { return 0 };
        let n = halves_up(m, 13 + (e - own).min(40) as u32).min(2047);
        halves_up(if minus == 1 { -n } else { n } * i64::from(size), 10)
    };
    (parts.map(on), e + bits - 1)
}

/// The length of (`a`, `b`): the largest of five lines that touch the circle, in 256ths.
fn length(a: i64, b: i64) -> i64 {
    let (a, b) = (a.abs(), b.abs());
    let (a, b) = (a.max(b), a.min(b));
    let most = [(256, 16), (250, 56), (238, 96), (221, 130), (197, 164)].iter().map(|&(p, q)| p * a + q * b).fold(0, i64::max);
    halves_up(most, 8)
}

/// The logarithm of `s`, 2048 of which are 2^`exponent`, in 256ths: eight straight pieces an octave.
fn log2(s: i64, exponent: i32) -> Option<i32> {
    const BASE: [i32; 8] = [2, 177, 332, 473, 601, 719, 829, 931];
    const SLOPE: [i32; 8] = [176, 155, 142, 129, 119, 110, 102, 95];
    if s == 0 {
        return None;
    }
    let bits = 64 - s.leading_zeros() as i32;
    let t = ((s << 13 >> bits) - 4096) as i32;
    let k = (t >> 9) as usize;
    Some((bits + exponent - 12 << 8) + (BASE[k] * 512 + SLOPE[k] * (t & 511) >> 11))
}

#[cfg(test)]
#[test]
fn levels_are_what_the_chip_gives() {
    let plain = Pick { bias: 0, min: 0, max: 0xfff, mip: 2, ratio: None };
    let one = Levels { first: 0, last: 8, least: 0 };
    let at = |p: &Pick, a: [f32; 2], b: [f32; 2], size| p.raw([[a[0], a[1], 0.0], [b[0], b[1], 0.0]], size, false, &one);
    // (a power of two is itself, a step of 4 and one of 16 texels along x 4 and 11/256: measured)
    assert_eq!(at(&plain, [1.0, 0.0], [0.0, 0.0], [256, 256, 1]), Some(8 << 8));
    assert_eq!(at(&plain, [4.0 / 256.0, 0.0], [16.0 / 256.0, 0.0], [256, 256, 1]), Some((4 << 8) + 11));
    assert_eq!(at(&plain, [0.0; 2], [f32::NAN, 0.0], [256, 256, 1]), None);
    // The five lines give 2 units in 2048 more than the length of (1, 1/32) has: the true one would be 0.
    assert_eq!(length(2048, 64), 2052);
    assert_ne!(length(2048, 64), (2048f64.hypot(64.0)).round() as i64);
    let long = Pick { ratio: Some(4), ..plain };
    assert_eq!(at(&long, [1.0, 0.0], [0.0, 0.0], [256, 256, 1]), Some(4 << 8));
    assert_eq!(at(&long, [1.0, 0.0], [0.0, 0.25], [256, 256, 1]), Some(6 << 8));
    assert_eq!(at(&long, [0.0; 2], [0.0; 2], [256, 256, 1]), Some(-64 << 8));
    // A least level above the last leaves nothing to read; the sampler's least one wins over its most.
    assert_eq!(long.limited(0, &Levels { first: 0, last: 1, least: 257 }), None);
    assert_eq!(Pick { min: 4 << 8, max: 2 << 8, ratio: None, ..long }.limited(0, &one), Some(4 << 8));
}
