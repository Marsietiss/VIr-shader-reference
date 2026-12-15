//! Images: loads, stores and samples of one-level linear images.
//!
//! The descriptor's fields are the guide's image resource (T#) and sampler (S#) tables, as the
//! public register files of the open drivers for this family name them. Only what a plain image
//! needs is known here: linear layout, one mip level, the buffer formats. Tiling, compression,
//! partial residency, samples and borders are refused by name.

use std::ops::Range;

use super::formats::{Format, Kind};
use super::num;
use super::run::{Machine, R, Wave};
use super::vector::{put, vgpr};
use crate::gfx10::{Fields, Operand};

/// The second dword of a descriptor that only numbers a view ([`unmade`]).
pub(super) const UNMADE: u32 = 0xD1AE_0000;

/// For a caller that makes its views up and does not know an image's dimension: a descriptor that
/// names view `k` and nothing else. The first instruction that reaches it ends the run with an
/// error [`asked`] understands.
pub fn unmade(k: u32) -> [u32; 8] {
    [k, UNMADE, 0, 0, 0, 0, 0, 0]
}

/// What the first instruction that reaches an [`unmade`] descriptor takes it for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wanted {
    /// The instruction's dimension.
    Image(u8),
    /// A buffer read by index, and the bytes of a record the instruction reaches.
    Records(u32),
    /// One read by byte; by a format; through scalars.
    Raw,
    Typed,
    Constants,
}

/// The view an error that an [`unmade`] descriptor gave names, what it is wanted as, and whether
/// the instruction writes it.
pub fn asked(error: &str) -> Option<(usize, Wanted, bool)> {
    let (_, rest) = error.split_once("unmade view ")?;
    let mut f = rest.split(' ');
    let k = f.next()?.parse().ok()?;
    let written = f.next()? == "written";
    let wanted = match (f.next()?, f.next().and_then(|n| n.parse().ok())) {
        ("image", Some(dim)) => Wanted::Image(dim as u8),
        ("records", Some(bytes)) => Wanted::Records(bytes),
        ("raw", _) => Wanted::Raw,
        ("typed", _) => Wanted::Typed,
        ("constants", _) => Wanted::Constants,
        _ => return None,
    };
    Some((k, wanted, written))
}

/// The error [`asked`] reads, for a descriptor whose first two dwords are `d`; none for one that is made.
pub(super) fn ask(d: &[u32], name: &str, wanted: Wanted) -> Option<String> {
    if d[1] != UNMADE {
        return None;
    }
    let how = if ["_store", "_atomic"].iter().any(|w| name.contains(w)) { "written" } else { "read" };
    let what = match wanted {
        Wanted::Image(dim) => format!("image {dim}"),
        Wanted::Records(bytes) => format!("records {bytes}"),
        Wanted::Raw => "raw 0".to_owned(),
        Wanted::Typed => "typed 0".to_owned(),
        Wanted::Constants => "constants 0".to_owned(),
    };
    Some(format!("unmade view {} {how} {what}", d[0]))
}

/// The address and the instruction's dimension of an image that was made for another one.
pub fn mistaken(error: &str) -> Option<(u64, u8)> {
    let (_, rest) = error.split_once("the image at ")?;
    let (at, dim) = rest.split_once(" is reached through dimension ")?;
    Some((at.parse().ok()?, dim.split(',').next()?.parse().ok()?))
}

/// An image descriptor.
struct Image {
    base: u64,
    format: Format,
    /// Width, height, depth or array layers.
    size: [u32; 3],
    kind: Shape,
    /// 0, 1, or X to W as 4 to 7, for each result component.
    select: [u32; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    D1,
    D2,
    D3,
    D2Array,
}

impl Image {
    fn of(d: &[u32]) -> R<Image> {
        let field = |w: usize, b: Range<u32>| d[w] >> b.start & ((1u64 << (b.end - b.start)) - 1) as u32;
        let kind = match field(3, 28..32) {
            8 => Shape::D1,
            9 => Shape::D2,
            10 => Shape::D3,
            13 => Shape::D2Array,
            t => return Err(format!("an image descriptor of type {t}")),
        };
        if field(3, 20..25) != 0 {
            return Err(format!("an image of tiling {}", field(3, 20..25)));
        }
        if field(3, 12..16) != 0 || field(3, 16..20) != 0 {
            return Err("an image of more than one mip level".to_owned());
        }
        if field(6, 21..22) != 0 {
            return Err("a compressed image".to_owned());
        }
        if field(4, 16..29) != 0 {
            return Err("an image view from a later array layer".to_owned());
        }
        Ok(Image {
            base: (u64::from(d[0]) | u64::from(d[1] & 0xff) << 32) << 8,
            format: Format::of(field(1, 20..29))?,
            size: [
                (field(1, 30..32) | field(2, 0..12) << 2) + 1,
                if kind == Shape::D1 { 1 } else { field(2, 14..30) + 1 },
                if matches!(kind, Shape::D3 | Shape::D2Array) { field(4, 0..13) + 1 } else { 1 },
            ],
            kind,
            select: std::array::from_fn(|k| d[3] >> (3 * k) & 7),
        })
    }
    /// The byte place of a texel, `None` outside the image. A linear row begins on 256 bytes.
    fn place(&self, at: [i64; 3]) -> Option<u64> {
        if at.iter().zip(self.size).any(|(&a, n)| a < 0 || a >= i64::from(n)) {
            return None;
        }
        let texel = self.format.size() as u64;
        let pitch = (u64::from(self.size[0]) * texel).next_multiple_of(256);
        let slice = (pitch * u64::from(self.size[1])).next_multiple_of(256);
        Some(self.base + at[2] as u64 * slice + at[1] as u64 * pitch + at[0] as u64 * texel)
    }
    /// A texel's four components after the descriptor's select; zeros outside.
    fn texel(&self, m: &mut Machine, at: [i64; 3]) -> R<[u32; 4]> {
        let Some(place) = self.place(at) else {
            m.open.insert("the fourth component of an image load outside the image");
            return Ok([0; 4]);
        };
        let bytes = (0..self.format.size() as u64).map(|k| m.mem.read(place + k, 1).map(|b| b as u8)).collect::<R<Vec<_>>>()?;
        let c = self.format.read(&bytes);
        let mut out = [0; 4];
        for (o, s) in out.iter_mut().zip(self.select) {
            *o = match s {
                0 => 0,
                1 => self.format.one(),
                4..=7 => c[s as usize - 4].unwrap_or(if s == 7 { self.format.one() } else { 0 }),
                s => return Err(format!("a destination select of {s}")),
            };
        }
        Ok(out)
    }
    /// [`Image::texel`] for a sampler: at a place with a -1 its border.
    fn sampled(&self, m: &mut Machine, s: &Sampler, at: [i64; 3]) -> R<[u32; 4]> {
        if !at.contains(&-1) {
            return self.texel(m, at);
        }
        if self.select != [4, 5, 6, 7] {
            m.open.insert("the border of an image whose view swaps its channels");
        }
        let one = |on: bool| if on { self.format.one() } else { 0 };
        Ok([one(s.border == 2), one(s.border == 2), one(s.border == 2), one(s.border != 0)])
    }
    fn whole(&self) -> bool {
        matches!(self.format.kind, Kind::Uint | Kind::Sint)
    }
}

/// A sampler descriptor: what a one-level image takes of it.
struct Sampler {
    clamp: [u32; 3],
    linear: bool,
    /// What lies outside an image of clamp 6: black without or with alpha, or white.
    border: u32,
}

impl Sampler {
    fn of(d: &[u32]) -> R<Sampler> {
        let clamp = [d[0] & 7, d[0] >> 3 & 7, d[0] >> 6 & 7];
        if d[0] >> 15 & 1 == 1 {
            return Err("a sampler of unnormalised coordinates".to_owned());
        }
        if d[0] >> 29 & 3 != 0 {
            return Err("a minimum or maximum filter".to_owned());
        }
        let (mag, min) = (d[2] >> 20 & 3, d[2] >> 22 & 3);
        // (which of them applies hangs on the level, which one mip level does not show)
        if mag != min || mag > 1 {
            return Err(format!("a sampler of filters {mag} and {min}"));
        }
        let border = d[3] >> 30;
        if clamp.contains(&BORDER) && border == 3 {
            return Err("a border colour from the table".to_owned());
        }
        Ok(Sampler { clamp, linear: mag == 1, border })
    }
}

/// The clamp whose texels outside the image are the border's.
const BORDER: u32 = 6;

/// A texel's number on one axis by the sampler's clamp; -1 for the border.
fn wrap(i: i64, n: u32, clamp: u32) -> R<i64> {
    let n = i64::from(n);
    Ok(match clamp {
        0 => i.rem_euclid(n),
        1 => {
            let i = i.rem_euclid(2 * n);
            if i < n { i } else { 2 * n - 1 - i }
        }
        2 => i.clamp(0, n - 1),
        BORDER => if (0..n).contains(&i) { i } else { -1 },
        c => return Err(format!("a sampler of clamp {c}")),
    })
}

pub(super) fn image(m: &mut Machine, w: &mut Wave, name: &str, fields: &Fields) -> R<()> {
    let Fields::Image { data, addr, rsrc, sampler, dmask, dim, unorm, a16, d16, tfe: false, lwe: false, .. } = fields else {
        return Err("an image instruction of partial residency".to_owned());
    };
    if name.starts_with("image_bvh") {
        return super::bvh::intersect(m, w, name, fields);
    }
    if *a16 && !matches!(name, "image_load" | "image_store") {
        return Err(format!("16-bit coordinates of {name}"));
    }
    let Operand::Scalar { code, dwords: 8 } = *rsrc else { return Err("an image descriptor of four dwords".to_owned()) };
    let on = m.on(w);
    if on.is_empty() {
        return Ok(());
    }
    let words = &w.s[usize::from(code)..usize::from(code) + 8];
    if let Some(e) = ask(words, name, Wanted::Image(*dim)) {
        return Err(e);
    }
    let image = Image::of(words)?;
    let coords = match (dim, image.kind) {
        (0, Shape::D1) => 1,
        (1, Shape::D2) => 2,
        (2, Shape::D3) | (5, Shape::D2Array) => 3,
        (d, k) => return Err(format!("the image at {} is reached through dimension {d}, a {k:?} one", image.base)),
    };
    let mut regs = Vec::new();
    for a in addr {
        let (r, n) = vgpr(Some(*a))?;
        regs.extend(r..r + usize::from(n));
    }
    let to = vgpr(Some(*data))?.0;
    let places = |w: &Wave, lane: usize| -> [i64; 3] {
        std::array::from_fn(|k| match k {
            _ if k >= coords => 0,
            // (two to a register, the lower half first; a texel's number has no sign)
            _ if *a16 => i64::from(w.vreg(regs[k / 2])[lane] >> (16 * (k % 2)) & 0xffff),
            _ => i64::from(w.vreg(regs[k])[lane] as i32),
        })
    };
    let mut out: Vec<(usize, [u32; 4])> = Vec::with_capacity(on.len());
    match name {
        "image_load" | "image_load_mip" | "image_store" if !*unorm => return Err("an image load of normalised coordinates".to_owned()),
        "image_load" => {
            for &l in &on {
                out.push((l, image.texel(m, places(w, l))?));
            }
        }
        // (the level comes last; there is one)
        "image_load_mip" => {
            for &l in &on {
                let level = w.vreg(regs[coords])[l];
                out.push((l, if level == 0 { image.texel(m, places(w, l))? } else { image.texel(m, [-1; 3])? }));
            }
        }
        // The level comes in the first register; the image's width, height, depth or layers, and levels
        // come back as whole numbers. (A level the image does not have is not known here.)
        "image_get_resinfo" => {
            let counts = [image.size[0], image.size[1], image.size[2], 1];
            for &l in &on {
                if w.vreg(regs[0])[l] != 0 {
                    m.open.insert("the size of a level an image does not have");
                }
                out.push((l, counts));
            }
        }
        "image_store" => {
            if *d16 {
                return Err("a 16-bit image store".to_owned());
            }
            for &l in &on {
                let mut c = [0; 4];
                let mut r = to;
                for (k, c) in c.iter_mut().enumerate() {
                    if dmask >> k & 1 == 1 {
                        *c = w.vreg(r)[l];
                        r += 1;
                    } else if image.format.bits[k] != 0 {
                        m.open.insert("the components an image store leaves out");
                    }
                }
                let bytes = image.format.write(c);
                if let Some(p) = image.place(places(w, l)) {
                    for (k, b) in bytes.into_iter().enumerate() {
                        m.mem.write(p + k as u64, 1, b.into())?;
                    }
                }
            }
            return Ok(());
        }
        "image_sample" | "image_sample_b" | "image_sample_l" | "image_sample_lz" | "image_gather4_lz" | "image_gather4_lz_o" => {
            let Some(Operand::Scalar { code, .. }) = *sampler else { return Err("a sampler outside the scalars".to_owned()) };
            let s = Sampler::of(&w.s[usize::from(code)..usize::from(code) + 4])?;
            if *unorm {
                return Err("a sample of unnormalised coordinates".to_owned());
            }
            for &l in &on {
                // (the level's bias comes first; with one level it changes nothing)
                // (so do a gather's texel offsets: six bits with a sign for each axis, a byte apart)
                let moved = name == "image_gather4_lz_o";
                let skip = usize::from(name == "image_sample_b" || moved);
                let by = if moved { w.vreg(regs[0])[l] } else { 0 };
                let by = [0, 8].map(|s| i64::from((by >> s << 26) as i32 >> 26));
                let at = std::array::from_fn(|k| if k < coords { f32::from_bits(w.vreg(regs[k + skip])[l]) } else { 0.0 });
                let got = if name.starts_with("image_gather4") { gather(m, &image, &s, at, by, *dmask)? } else { sample(m, &image, &s, at)? };
                out.push((l, got));
            }
        }
        _ => return Err("not in the reference".to_owned()),
    }
    // A gather gives four texels' one component; every other read the mask's components in order.
    let kept: Vec<usize> = if name.starts_with("image_gather4") { (0..4).collect() } else { (0..4).filter(|k| dmask >> k & 1 == 1).collect() };
    for (l, c) in out {
        for (n, &k) in kept.iter().enumerate() {
            if !*d16 {
                put(w, to + n, l, c[k]);
                continue;
            }
            let half = if image.whole() {
                c[k] & 0xffff
            } else {
                m.open.insert("how a 16-bit image result rounds");
                num::round(num::value(c[k].into(), num::F32, false), num::F16, 0, false) as u32
            };
            let old = w.vreg(to + n / 2)[l];
            let x = match (n % 2, n + 1 == kept.len()) {
                (1, _) => old & 0xffff | half << 16,
                (_, true) => old & 0xffff_0000 | half,
                _ => half,
            };
            put(w, to + n / 2, l, x);
        }
    }
    Ok(())
}

/// The lower texel on each axis and the weight of the next one, in 256ths.
fn footprint(m: &mut Machine, image: &Image, at: [f32; 3], axis: usize) -> (i64, f64) {
    let x = f64::from(at[axis]) * f64::from(image.size[axis]);
    if x.is_nan() || x.abs() > 1e9 {
        m.open.insert("a sample at a coordinate that is no number or far outside");
        return (0, 0.0);
    }
    // The guide gives a filter's weights eight bits; how the place is rounded to them it does not say.
    let mut fixed = ((x - 0.5) * 256.0).round();
    if fixed != (x - 0.5) * 256.0 {
        // (as if it were rounded down or up instead)
        fixed = ((x - 0.5) * 256.0 + 0.5 * super::num::nudge()).round();
        m.open.insert("how a sample's place is rounded to 256ths of a texel");
    }
    ((fixed / 256.0).floor() as i64, fixed.rem_euclid(256.0) / 256.0)
}

fn sample(m: &mut Machine, image: &Image, s: &Sampler, at: [f32; 3]) -> R<[u32; 4]> {
    let axes = match image.kind {
        Shape::D1 => 1,
        Shape::D3 => 3,
        _ => 2,
    };
    let layer = if image.kind == Shape::D2Array {
        if at[2].is_nan() || (at[2] - at[2].floor() - 0.5).abs() < 1.0 / 256.0 {
            m.open.insert("the array layer of a sample half way between two");
        }
        (f64::from(at[2]) + 0.5).floor().clamp(0.0, f64::from(image.size[2] - 1)) as i64
    } else {
        0
    };
    if !s.linear {
        let mut p = [0, 0, layer];
        for k in 0..axes {
            let x = f64::from(at[k]) * f64::from(image.size[k]);
            if x.is_nan() || x.abs() > 1e9 {
                m.open.insert("a sample at a coordinate that is no number or far outside");
            }
            if (x - x.round()).abs() < 1.0 / 256.0 {
                m.open.insert("which texel a point sample on a texel's edge takes");
            }
            p[k] = wrap(x.floor() as i64, image.size[k], s.clamp[k])?;
        }
        return image.sampled(m, s, p);
    }
    if image.whole() {
        return Err("a filtered sample of whole numbers".to_owned());
    }
    let mut low = [(0i64, 0f64); 3];
    for (k, l) in low.iter_mut().enumerate().take(axes) {
        *l = footprint(m, image, at, k);
    }
    let mut sum = [0f64; 4];
    for corner in 0..1usize << axes {
        let (mut p, mut weight) = ([0, 0, layer], 1.0);
        for k in 0..axes {
            let up = corner >> k & 1;
            p[k] = wrap(low[k].0 + up as i64, image.size[k], s.clamp[k])?;
            weight *= if up == 1 { low[k].1 } else { 1.0 - low[k].1 };
        }
        let c = image.sampled(m, s, p)?;
        if weight != 0.0 {
            for (s, c) in sum.iter_mut().zip(c) {
                *s += weight * f64::from(f32::from_bits(c));
            }
        }
    }
    m.open.insert("the last places of a filtered sample");
    Ok(sum.map(|v| ((v + v * super::num::nudge() * f64::from(f32::EPSILON)) as f32).to_bits()))
}

/// The four texels a linear filter would take, one component of each: X is the lower left one
/// (the next row), then against the clock.
fn gather(m: &mut Machine, image: &Image, s: &Sampler, at: [f32; 3], by: [i64; 2], dmask: u8) -> R<[u32; 4]> {
    if image.kind != Shape::D2 || !dmask.is_power_of_two() {
        return Err("a gather other than of one component of a 2D image".to_owned());
    }
    let k = dmask.trailing_zeros() as usize;
    let low = [footprint(m, image, at, 0).0 + by[0], footprint(m, image, at, 1).0 + by[1]];
    let mut out = [0; 4];
    for (o, (dx, dy)) in out.iter_mut().zip([(0, 1), (1, 1), (1, 0), (0, 0)]) {
        let p = [wrap(low[0] + dx, image.size[0], s.clamp[0])?, wrap(low[1] + dy, image.size[1], s.clamp[1])?, 0];
        *o = image.sampled(m, s, p)?[k];
    }
    Ok(out)
}

#[test]
fn a_clamp_gives_the_texel_or_the_border() {
    let of = |clamp| [-5, -1, 0, 3, 4, 9].map(|i| wrap(i, 4, clamp));
    assert_eq!(of(0), [3, 3, 0, 3, 0, 1].map(Ok));
    assert_eq!(of(1), [3, 0, 0, 3, 3, 1].map(Ok));
    assert_eq!(of(2), [0, 0, 0, 3, 3, 3].map(Ok));
    assert_eq!(of(BORDER), [-1, -1, 0, 3, -1, -1].map(Ok));
    assert!(of(4).iter().all(Result::is_err), "half borders are not known");
}
