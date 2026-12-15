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
    /// The same of an image of one 32-bit whole number a texel, which an atomic takes.
    Counts(u8),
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
        ("counts", Some(dim)) => Wanted::Counts(dim as u8),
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
        Wanted::Counts(dim) => format!("counts {dim}"),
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
    /// Six square faces a layer, as a 2D array's layers (+X, -X, +Y, -Y, +Z, -Z).
    Cube,
}

impl Image {
    fn of(d: &[u32]) -> R<Image> {
        let field = |w: usize, b: Range<u32>| d[w] >> b.start & ((1u64 << (b.end - b.start)) - 1) as u32;
        let kind = match field(3, 28..32) {
            8 => Shape::D1,
            9 => Shape::D2,
            10 => Shape::D3,
            11 => Shape::Cube,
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
                if matches!(kind, Shape::D3 | Shape::D2Array | Shape::Cube) { field(4, 0..13) + 1 } else { 1 },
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
                4..=7 => c[self.format.stands_for(s as usize - 4)].unwrap_or(0),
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
    /// [`Image::sampled`] for a point sample: of a float format every NaN is 0xffc00000 and a 32-bit denormal a
    /// zero of its sign, where a load passes both on (gfx1036, seven formats: builds\igpu-oracle\nanimg.py;
    /// the guide is silent: U_Lim for the console).
    fn picked(&self, m: &mut Machine, s: &Sampler, at: [i64; 3]) -> R<[u32; 4]> {
        let c = self.sampled(m, s, at)?;
        if self.whole() {
            return Ok(c);
        }
        Ok(c.map(|x| match x & 0x7fff_ffff {
            0x7f80_0001.. => 0xffc0_0000,
            0..0x80_0000 => x & 1 << 31,
            _ => x,
        }))
    }
    /// The compare of a texel's first component with a compare value, as 1.0 or 0.0 (gfx1036:
    /// builds\igpu-oracle\cmpprobe.py; the value on the left: `value < texel` for less).
    fn compared(&self, m: &mut Machine, s: &Sampler, at: [i64; 3], value: f32) -> R<f64> {
        if at.contains(&-1) {
            m.open.insert("the border of a compare sample");
            return Ok(0.0);
        }
        let Some(place) = self.place(at) else { return Ok(0.0) };
        let bytes = (0..self.format.size() as u64).map(|k| m.mem.read(place + k, 1).map(|b| b as u8)).collect::<R<Vec<_>>>()?;
        let raw = self.format.read(&bytes)[0].unwrap_or(0);
        let Some(yes) = depth_compare(s.compare, self.format.kind, self.format.bits, value, raw) else {
            m.open.insert("a compare sample of a format other than 32_FLOAT and 16_UNORM");
            return Ok(0.0);
        };
        Ok(if yes { 1.0 } else { 0.0 })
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
    /// Bit 28 of word 0: a cube's filter stays on its face (else it takes the next face's texels).
    no_cube_wrap: bool,
    /// The compare of a compare sample (`_c`): 0 never, 1 less, 2 equal, 3 less or equal, 4 greater, 5 not
    /// equal, 6 greater or equal, 7 always; the compare value on the left.
    compare: u32,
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
        Ok(Sampler { clamp, linear: mag == 1, border, compare: d[0] >> 12 & 7, no_cube_wrap: d[0] >> 28 & 1 == 1 })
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
    let Fields::Image { data, addr, rsrc, sampler, dmask, dim, unorm, a16, d16, tfe: false, lwe: false, cache, .. } = fields else {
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
    if let Some(e) = ask(words, name, if name.starts_with("image_atomic") { Wanted::Counts(*dim) } else { Wanted::Image(*dim) }) {
        return Err(e);
    }
    let image = Image::of(words)?;
    let coords = match (dim, image.kind) {
        (0, Shape::D1) => 1,
        (1, Shape::D2) => 2,
        (2, Shape::D3) | (3, Shape::Cube) | (5, Shape::D2Array) => 3,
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
    if let Some(op) = name.strip_prefix("image_atomic_") {
        // gfx1036 (builds\igpu-oracle\atomprobe.py, R32 uint and sint): as a buffer atomic on the texel, lane
        // after lane; with glc the texel's value before; outside the image nothing is changed and 0 comes back.
        if !*unorm {
            return Err("an image atomic of normalised coordinates".to_owned());
        }
        if !image.whole() || image.format.size() != 4 || image.format.bits[1] != 0 {
            return Err("an image atomic on a format other than R32 uint or sint".to_owned());
        }
        for &l in &on {
            let x = w.vreg(to)[l];
            let compare = if op == "cmpswap" { w.vreg(to + 1)[l] } else { 0 };
            let old = match image.place(places(w, l)) {
                Some(p) => {
                    let old = m.mem.read(p, 4)?;
                    m.mem.write(p, 4, super::run::atomic(op, old, x, compare)?)?;
                    old
                }
                None => 0,
            };
            if cache.glc {
                put(w, to, l, old);
            }
        }
        return Ok(());
    }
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
        "image_sample" | "image_sample_b" | "image_sample_l" | "image_sample_lz" | "image_sample_c_lz" | "image_gather4_lz" | "image_gather4_lz_o" => {
            let Some(Operand::Scalar { code, .. }) = *sampler else { return Err("a sampler outside the scalars".to_owned()) };
            let s = Sampler::of(&w.s[usize::from(code)..usize::from(code) + 4])?;
            if *unorm {
                return Err("a sample of unnormalised coordinates".to_owned());
            }
            for &l in &on {
                // (the level's bias comes first; with one level it changes nothing)
                // (so do a gather's texel offsets: six bits with a sign for each axis, a byte apart)
                let moved = name == "image_gather4_lz_o";
                // (and a compare sample's value)
                let skip = usize::from(name == "image_sample_b" || moved || name == "image_sample_c_lz");
                let compare = (name == "image_sample_c_lz").then(|| f32::from_bits(w.vreg(regs[0])[l]));
                let by = if moved { w.vreg(regs[0])[l] } else { 0 };
                let by = [0, 8].map(|s| i64::from((by >> s << 26) as i32 >> 26));
                let at = std::array::from_fn(|k| if k < coords { f32::from_bits(w.vreg(regs[k + skip])[l]) } else { 0.0 });
                let got = if name.starts_with("image_gather4") { gather(m, &image, &s, at, by, *dmask)? } else { sample(m, &image, &s, at, compare)? };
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

/// `LARP_REFERENCE_PLACE=card` (tests; unset: the rules below): a sample's place as the RTX 5080
/// takes it (measured, `emit/filter_probe_tests.rs`), to ask whether a difference from this
/// card is its place alone. It is not the console's rule.
fn card_place() -> bool {
    static CARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CARD.get_or_init(|| std::env::var("LARP_REFERENCE_PLACE").is_ok_and(|v| v == "card"))
}

/// A coordinate as that card keeps it: 21 bits below the point; a NaN is a half, a denormal 0.
fn cut(u: f32) -> f64 {
    if u.is_nan() {
        return 0.5;
    }
    if u.is_subnormal() {
        return 0.0;
    }
    let one = f64::from(1u32 << 21);
    (f64::from(u) * one).floor() / one
}

/// The lower texel on each axis and the weight of the next one, in 256ths.
fn footprint(m: &mut Machine, image: &Image, at: [f32; 3], axis: usize) -> (i64, f64) {
    let x = f64::from(at[axis]) * f64::from(image.size[axis]);
    if (x.is_nan() && !card_place()) || x.abs() > 1e9 {
        m.open.insert("a sample at a coordinate that is no number or far outside");
        return (0, 0.0);
    }
    if card_place() {
        let fixed = ((cut(at[axis]) * f64::from(image.size[axis]) - 0.5) * 256.0 + 0.5).floor();
        return ((fixed / 256.0).floor() as i64, fixed.rem_euclid(256.0) / 256.0);
    }
    // The guide gives a filter's weights eight bits and does not say how the place is rounded to
    // them: the exact place to the nearest 256th, a half to the even one, at every width and on
    // both sides of 0 (gfx1036: builds\igpu-oracle\texwidth.py, widths 2 to 16384; teximg.py place).
    filter_place(x)
}

/// gfx1036: the place of a filter (x = u times the width) to the nearest 256th of a texel, a half to the even one;
/// the lower texel and the next one's weight.
fn filter_place(x: f64) -> (i64, f64) {
    let fixed = ((x - 0.5) * 256.0).round_ties_even();
    ((fixed / 256.0).floor() as i64, fixed.rem_euclid(256.0) / 256.0)
}

/// gfx1036's filter of a unorm image of `bits` (8 or 16) a component: `s` is the sum of texel (a whole
/// number) x weight in 65536ths. It is taken to a multiple of 8 (a half to the even one), divided by
/// 2^bits - 1 as copies of itself shifted by `bits` at a time, each cut at 2^-34, and the 34-bit
/// fraction made an f32 whose dropped bits round up when the first of them is set. Fits every lane of
/// builds\igpu-oracle\unormrule7.py (222,208 lanes, R8/RGBA8, one and two axes) and unorm16rule.py
/// (217,088, R16); the guide does not say.
fn unorm_filter(s: u64, bits: u32) -> u32 {
    let lo = s >> 3 << 3;
    let s = if s - lo > 4 || (s - lo == 4 && lo >> 3 & 1 == 1) { lo + 8 } else { lo };
    let (mut v, mut shift) = (0u64, 18 - i64::from(bits));
    loop {
        let t = if shift >= 0 { s << shift } else { s >> -shift };
        if t == 0 && shift < 0 {
            break;
        }
        v += t;
        shift -= i64::from(bits);
    }
    if v == 0 {
        return 0;
    }
    let drop = (64 - v.leading_zeros()).saturating_sub(24);
    let mut kept = v >> drop;
    if drop > 0 && v >> (drop - 1) & 1 == 1 {
        kept += 1;
    }
    ((kept as f64 * 2f64.powi(drop as i32 - 34)) as f32).to_bits()
}

/// gfx1036's filter of 32-bit float texels: `terms` are (texel bits, weight in 2^-`wbits`). The exact
/// sum is floored (toward -infinity) to 35 significant bits, rounded to 29 bits (a half to the even
/// one), then to the f32 (a half to the even one). Fits every lane of builds\igpu-oracle\floatsum3.py
/// (655,360 lanes: 2x2 R32F probes at all 256x256 weights, single texels and cancelling ones; a floor
/// to 34 or 36 bits, a cut toward zero or halves up at 29 bits each miss) and blendfit7.py (9,780 random
/// R32F/RGBA32F blend components; exact rounding fits 9,637). Finite texels only; the guide does not say.
fn float_filter(terms: &[(u32, u64)], wbits: i32) -> u32 {
    float_round(float_sum(terms), wbits)
}

/// The exact sum of texel x weight in units of 2^(-149 - wbits), two's complement over 320 bits.
fn float_sum(terms: &[(u32, u64)]) -> [u64; 5] {
    let mut acc = [0u64; 5];
    for &(bits, w) in terms {
        let e = (bits >> 23 & 255) as u32;
        let m = u64::from(bits & 0x7f_ffff | if e > 0 { 0x80_0000 } else { 0 });
        let (v, shift) = (m * w, e.max(1) - 1);
        if v == 0 {
            continue;
        }
        let mut x = [0u64; 5];
        let (limb, off) = ((shift / 64) as usize, shift % 64);
        x[limb] = v << off;
        if off > 0 && limb + 1 < 5 {
            x[limb + 1] = v >> (64 - off);
        }
        if bits >> 31 == 1 {
            negate(&mut x);
        }
        let mut carry = false;
        for (a, b) in acc.iter_mut().zip(x) {
            let (t, c1) = a.overflowing_add(b);
            let (t, c2) = t.overflowing_add(u64::from(carry));
            *a = t;
            carry = c1 || c2;
        }
    }
    acc
}

fn add320(a: &mut [u64; 5], b: [u64; 5]) {
    let mut carry = false;
    for (a, b) in a.iter_mut().zip(b) {
        let (t, c1) = a.overflowing_add(b);
        let (t, c2) = t.overflowing_add(u64::from(carry));
        *a = t;
        carry = c1 || c2;
    }
}

/// The length in bits of the magnitude of a 320-bit two's complement number (0 for 0).
fn len320(x: [u64; 5]) -> i32 {
    let mut x = x;
    if x[4] >> 63 == 1 {
        negate(&mut x);
    }
    (0..5).rev().find(|&i| x[i] != 0).map_or(0, |i| i as i32 * 64 + 64 - x[i].leading_zeros() as i32)
}

/// A 3-D filter's two slices (each an exact sum, z weight included): when both are not 0 their sum is
/// rounded, a half to the even one, to the grid 29 bits below the larger one's leading bit
/// (builds\igpu-oracle\vol3dz3.py, vol3dfit5.py: 220,729 of 221,880 lanes; one sum alone 217,369).
fn float_slices(a: [u64; 5], b: [u64; 5]) -> [u64; 5] {
    let (la, lb) = (len320(a), len320(b));
    let mut s = a;
    add320(&mut s, b);
    if la == 0 || lb == 0 {
        return s;
    }
    let sh = la.max(lb) - 29;
    if sh <= 0 {
        return s;
    }
    let negative = s[4] >> 63 == 1;
    if negative {
        negate(&mut s);
    }
    let bit = |x: &[u64; 5], i: i32| x[(i / 64) as usize] >> (i % 64) & 1 == 1;
    let half = bit(&s, sh - 1);
    let rest = (0..sh - 1).any(|i| bit(&s, i));
    let up = half && (rest || bit(&s, sh));
    for i in 0..sh {
        s[(i / 64) as usize] &= !(1u64 << (i % 64));
    }
    if up {
        let mut one = [0u64; 5];
        one[(sh / 64) as usize] = 1 << (sh % 64);
        add320(&mut s, one);
    }
    if negative {
        negate(&mut s);
    }
    s
}

/// [`float_filter`]'s rounding of an exact sum: floored to 35 bits, to 29 bits, to the f32.
fn float_round(acc: [u64; 5], wbits: i32) -> u32 {
    let mut acc = acc;
    let negative = acc[4] >> 63 == 1;
    if negative {
        negate(&mut acc);
    }
    let Some(top) = (0..5).rev().find(|&i| acc[i] != 0) else {
        return 0;
    };
    let len = top as i32 * 64 + 64 - acc[top].leading_zeros() as i32;
    // the magnitude's bits from `lo` up (at most 64 of them), and whether any bit below `lo` is set
    let take = |lo: i32| -> (u64, bool) {
        if lo <= 0 {
            return (acc[0] << -lo, false);
        }
        let (limb, off) = ((lo / 64) as usize, lo % 64);
        let mut v = acc[limb] >> off;
        if off > 0 && limb + 1 < 5 {
            v |= acc[limb + 1] << (64 - off);
        }
        let below = acc[..limb].iter().any(|&a| a != 0) || acc[limb] & ((1u64 << off) - 1) != 0;
        (v, below)
    };
    let mut shift = (len - 35).max(0);
    let (mut q, below) = take(shift);
    if negative && below {
        q += 1;
    }
    for p in [29, 24] {
        let n = 64 - q.leading_zeros() as i32;
        if n > p {
            let d = n - p;
            let (k, r, half) = (q >> d, q & ((1u64 << d) - 1), 1u64 << (d - 1));
            q = if r > half || (r == half && k & 1 == 1) { k + 1 } else { k };
            shift += d;
        }
    }
    let v = q as f64 * 2f64.powi(shift - 149 - wbits);
    (if negative { -v } else { v } as f32).to_bits()
}

/// gfx1036's filter of 32 or 16-bit float texels (`terms`: f32 texel bits, weight in 65536ths, weights
/// above 0 only, in 2^-`wbits`), from builds\igpu-oracle\blendspec.py, floatdenorm.py and the floatw2d.py probes:
/// a NaN, or +inf with -inf, among the texels gives 0xffc00000; else an infinity gives itself. An f32
/// denormal texel counts as 0 (floatw2d 0:3f7565c0 3:80011111: flushed 65,536 of 65,536, kept misses
/// the 201 lanes where it decides a 29-bit tie); a half's denormal is a normal f32 and stays. Halves
/// are aligned first ([`halves_aligned`]). The sum by [`float_filter`]; a result below 2^-126 is +0,
/// and so is a zero sum (all texels -0: +0 at every weight but a lone texel of full weight, -0).
fn float_lanes(t: &[(u32, u64)], half: bool, wbits: i32, z: &[u8]) -> u32 {
    let nan = t.iter().any(|&(b, _)| b & 0x7fff_ffff > 0x7f80_0000);
    let (up, down) = (t.iter().any(|&(b, _)| b == 0x7f80_0000), t.iter().any(|&(b, _)| b == 0xff80_0000));
    if nan || (up && down) {
        return 0xffc0_0000;
    }
    if up || down {
        return if up { 0x7f80_0000 } else { 0xff80_0000 };
    }
    let t: Vec<(u32, u64)> = t.iter().map(|&(b, w)| (if b >> 23 & 255 == 0 { b & 0x8000_0000 } else { b }, w)).collect();
    let t = if half { halves_aligned(&t) } else { t };
    if let [(0x8000_0000, _)] = t[..] {
        return 0x8000_0000;
    }
    let r = if z.len() == t.len() && !z.is_empty() {
        let slice = |k: u8| float_sum(&t.iter().zip(z).filter(|&(_, &zz)| zz == k).map(|(&x, _)| x).collect::<Vec<_>>());
        float_round(float_slices(slice(0), slice(1)), wbits)
    } else {
        float_filter(&t, wbits)
    };
    if r >> 23 & 255 == 0 { 0 } else { r }
}

/// gfx1036 filters halves (and 11 and 10-bit floats) as the f32 texels they make, each first cut (toward 0) to 21 bits below the
/// leading bit of the largest texel of weight above 0 (a texel of weight 0 does not count). Fits every
/// finite component of the R16F/RGBA16F blends (builds\igpu-oracle\blendfit8.py, 9,641, the specials'
/// 65504 and 6e-8 among them; 20 or 22 bits, floor or even each miss) and floatw2d-h-0_1742-3_c42f.npy
/// (65,536 lanes; letting a weight-0 texel count misses all 511 lanes where one is the largest).
fn halves_aligned(t: &[(u32, u64)]) -> Vec<(u32, u64)> {
    let top = t.iter().filter(|(b, _)| b & 0x7fff_ffff != 0).map(|(b, _)| b >> 23 & 255).max().unwrap_or(0);
    t.iter()
        .map(|&(b, w)| {
            if b & 0x7fff_ffff == 0 {
                return (b, w);
            }
            let drop = top - (b >> 23 & 255) + 3;
            (if drop >= 24 { 0 } else { b & !((1u32 << drop) - 1) }, w)
        })
        .collect()
}

fn negate(x: &mut [u64; 5]) {
    let mut carry = true;
    for a in x.iter_mut() {
        let (t, c) = (!*a).overflowing_add(u64::from(carry));
        *a = t;
        carry = c;
    }
}

#[test]
fn a_float_filter_gives_what_the_chip_gives() {
    // chip (floatw2d.py): texel 1 + 2^-23 alone at weight 95/65536 gives 0x3abe0002 (exact rounding:
    // 0x3abe0001); 0x3f800001 at (256-a)(256-b) with 0xbf7fffff at a(256-b), b 74 a 59, gives
    // 0x3ec43802 (the floor at 35 bits decides). Planted: the exactly rounded sum must differ.
    let t = |x: f32| x.to_bits();
    let one_up = f32::from_bits(0x3f80_0001);
    assert_eq!(float_filter(&[(t(one_up), 95)], 16), 0x3abe_0002);
    assert_ne!((f64::from(one_up) * 95.0 / 65536.0) as f32, f32::from_bits(0x3abe_0002), "planted");
    let pair = [(0x3f80_0001, 197 * 182), (0xbf7f_ffff, 59 * 182)];
    assert_eq!(float_filter(&pair, 16), 0x3ec4_3802);
    assert_eq!(float_filter(&[(t(1.5), 65536)], 16), t(1.5));
    assert_eq!(float_filter(&[(t(-2.0), 32768), (t(2.0), 32768)], 16), 0);
    // halves (floatw2d.py HALF=1): 0x1742 at (256-a)(256-b) with 0xc42f at ab, a 1 b 1, gives
    // 0x3addd2e8: the small half keeps only its bits down to 21 below the large one's leading bit.
    // Planted: the halves unaligned must differ.
    let h = |x: u16| {
        let x = u32::from(x);
        (x & 0x8000) << 16 | ((x >> 10 & 31) + 112) << 23 | (x & 0x3ff) << 13
    };
    let pair = [(h(0x1742), 255 * 255), (h(0xc42f), 1)];
    assert_eq!(float_filter(&halves_aligned(&pair), 16), 0x3add_d2e8);
    assert_ne!(float_filter(&pair, 16), 0x3add_d2e8, "planted");
    // specials, flushes and zeros (blendspec.py, floatdenorm.py, floatw2d.py)
    let inf = f32::INFINITY.to_bits();
    assert_eq!(float_lanes(&[(inf, 1), (t(1.0), 3)], false, 16, &[]), inf);
    assert_eq!(float_lanes(&[(inf, 1), (inf | 1 << 31, 3)], false, 16, &[]), 0xffc0_0000);
    assert_eq!(float_lanes(&[(0x7fc0_0000, 1), (t(1.0), 3)], true, 16, &[]), 0xffc0_0000);
    assert_eq!(float_lanes(&[(0x0012_3456, 65536)], false, 16, &[]), 0);
    assert_eq!(float_lanes(&[(0x8000_0000, 65536)], false, 16, &[]), 0x8000_0000);
    assert_eq!(float_lanes(&[(0x8000_0000, 1), (0x8000_0000, 65535)], false, 16, &[]), 0);
    // a lone negative f32 denormal: -0 at full weight, +0 below it (floatw2d 0:80011111, 65,536 lanes)
    assert_eq!(float_lanes(&[(0x8001_1111, 65536)], false, 16, &[]), 0x8000_0000);
    assert_eq!(float_lanes(&[(0x8001_1111, 65535), (0, 1)], false, 16, &[]), 0);
    // 0x3f7565c0 at (256-a)(256-b) with the denormal 0x80011111 at ab, a 50 b 8: the chip 0x3f3f4c22
    let pair = [(0x3f75_65c0, 206 * 248), (0x8001_1111, 400)];
    assert_eq!(float_lanes(&pair, false, 16, &[]), 0x3f3f_4c22);
    // 3-D (vol3d.py 0:3fabcdef 4:bfa9876b, a 1 b 0 c 128): the chip 0x3c110f60; one exact sum gives 0x3c110f5f
    let cross = [(0x3fab_cdef, 65280 * 128), (0xbfa9_876b, 65280 * 128)];
    assert_eq!(float_lanes(&cross, false, 24, &[0, 1]), 0x3c11_0f60);
    assert_ne!(float_lanes(&cross, false, 24, &[]), 0x3c11_0f60, "planted: one sum must differ");
    assert_ne!(float_filter(&pair, 16), float_filter(&pair[..1], 16), "planted: a kept denormal must differ here");
}

#[test]
fn a_unorm_filter_gives_what_the_chip_gives() {
    // chip (unormw2d.py, unormfit.py): R8 texel 255 at weight 1/65536; texel 1 at 5/65536 and 4/65536;
    // one axis, texels 0 and 1, weight 1/256; R16 one texel 65535 at weight 1/65536
    assert_eq!(unorm_filter(255, 8), 0x3780_8080);
    assert_eq!(unorm_filter(5, 8), 0x3500_8000);
    assert_eq!(unorm_filter(4, 8), 0);
    assert_eq!(unorm_filter(256, 8), 0x3780_8080);
    assert_eq!(unorm_filter(65535 * 65536, 16), 0x3f80_0000);
    // planted: the exact value rounded once is another number at each of these
    assert_ne!((5.0f64 / (65536.0 * 255.0)) as f32, f32::from_bits(0x3500_8000));
    assert_ne!((1.0f64 / 65280.0) as f32, f32::from_bits(0x3780_8080));
}

/// gfx1036: the texel of a point sample (x = u times the width): the place to the nearest 256th, then the one below.
fn point_texel(x: f64) -> i64 {
    ((x * 256.0).round_ties_even() / 256.0).floor() as i64
}

fn sample(m: &mut Machine, image: &Image, s: &Sampler, at: [f32; 3], compare: Option<f32>) -> R<[u32; 4]> {
    // A compare sample: each texel's compare (1 or 0) is filtered as a sample of it would be, and the result
    // goes to every component the descriptor selects X to W for; a 0 or 1 select stays 0 or 1 (gfx1036:
    // cmpprobe.py select; GEQUAL tells the two apart). A format that does not compare ([`depth_compare`])
    // gives 0 to X..W even for ALWAYS, 0 for a 0 select and the WHOLE NUMBER 1 (not 1.0) for a 1 select:
    // cases-cmp cmp-point-f1-* (R8 unorm, every function) and cmp-rg32f-sel4567/sel5401 (RG32F).
    if compare.is_some() && depth_compare(0, image.format.kind, image.format.bits, 0.0, 0).is_none() {
        let seen = matches!((image.format.kind, image.format.bits), (Kind::Unorm, [8, 0, 0, 0]) | (Kind::Float, [32, 32, 0, 0]));
        if !seen {
            m.open.insert("a compare sample of a format that does not compare, other than R8 unorm and RG32F");
        }
        return Ok(image.select.map(|k| u32::from(k == 1)));
    }
    if image.kind == Shape::Cube {
        if compare.is_some() {
            return Err("a compare sample of a cube image".to_owned());
        }
        return cube(m, image, s, at);
    }
    let finish = |bits: u32| image.select.map(|k| match k {
        0 => 0,
        1 => image.format.one(),
        _ => bits,
    });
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
            let x = if card_place() { cut(at[k]) } else { f64::from(at[k]) } * f64::from(image.size[k]);
            if x.is_nan() || x.abs() > 1e9 {
                m.open.insert("a sample at a coordinate that is no number or far outside");
            }
            // gfx1036 (builds\igpu-oracle\pointfit.py, 2,940 lanes at widths 7, 64 and 1000, exact edges, 1/512 and
            // 1/1024 either side, one float step either side): the place is snapped to the nearest 256th of a
            // texel first, then the texel is the one below. So a sample within half a 256th under an edge takes
            // the upper texel. Ties: up and to even give the same texel (an edge is a multiple of 256, even).
            // The guide does not say. Under the test-only 5080 switch: the floor of its cut place, as before.
            let i = if card_place() { x.floor() as i64 } else { point_texel(x) };
            p[k] = wrap(i, image.size[k], s.clamp[k])?;
        }
        if let Some(v) = compare {
            return Ok(finish((image.compared(m, s, p, v)? as f32).to_bits()));
        }
        return image.picked(m, s, p);
    }
    if image.whole() && compare.is_none() {
        return Err("a filtered sample of whole numbers".to_owned());
    }
    let mut low = [(0i64, 0f64); 3];
    for (k, l) in low.iter_mut().enumerate().take(axes) {
        *l = footprint(m, image, at, k);
    }
    let mut sum = [0f64; 4];
    // An image of 8 or 16-bit unorm components, filtered on one or two axes, sums whole numbers
    // ([`unorm_filter`]); `whole` holds texel x weight in 65536ths. A compare's 1 is the full texel.
    let bits = image.format.bits[0];
    let unorm = image.format.kind == Kind::Unorm
        && matches!(bits, 8 | 16)
        && image.format.bits.iter().all(|&b| b == 0 || b == bits)
        && axes <= 2
        && !card_place();
    let mut whole = [0u64; 4];
    let float32 = image.format.kind == Kind::Float
        && image.format.bits.iter().all(|&b| b == 0 || b == 32)
        && axes <= 3
        && !card_place();
    // (16-bit floats and R11G11B10F alike: builds\igpu-oracle\blendfit36.py, 3,072 of 3,072 components)
    let half16 = image.format.kind == Kind::Float
        && image.format.bits.iter().all(|&b| b == 0 || (10..=16).contains(&b))
        && axes <= 3
        && !card_place();
    let mut terms: [Vec<(u32, u64)>; 4] = Default::default();
    let mut zs: Vec<u8> = Vec::new();
    for corner in 0..1usize << axes {
        let (mut p, mut weight) = ([0, 0, layer], 1.0);
        let mut w65536 = if axes == 1 { 256 } else { 1 };
        for k in 0..axes {
            let a = (low[k].1 * 256.0) as u64;
            w65536 *= if corner >> k & 1 == 1 { a } else { 256 - a };
        }
        for k in 0..axes {
            let up = corner >> k & 1;
            p[k] = wrap(low[k].0 + up as i64, image.size[k], s.clamp[k])?;
            weight *= if up == 1 { low[k].1 } else { 1.0 - low[k].1 };
        }
        if axes == 2 && card_place() {
            // (that card keeps the far corner's weight to 256ths, a half going up, and takes the
            // other three from it and the two places)
            let [a, b] = [low[0].1 * 256.0, low[1].1 * 256.0];
            let far = (a * b / 256.0 + 0.5).floor();
            weight = [256.0 - a - b + far, a - far, b - far, far][corner] / 256.0;
        }
        if let Some(v) = compare {
            let c = image.compared(m, s, p, v)?;
            sum[0] += weight * c;
            whole[0] += w65536 * (c as u64) * ((1 << bits) - 1);
            continue;
        }
        let c = image.sampled(m, s, p)?;
        if unorm {
            let full = f64::from((1u32 << bits) - 1);
            for (s, c) in whole.iter_mut().zip(c) {
                *s += w65536 * (f64::from(f32::from_bits(c)) * full).round() as u64;
            }
            continue;
        }
        if weight != 0.0 {
            for (s, c) in sum.iter_mut().zip(c) {
                *s += weight * f64::from(f32::from_bits(c));
            }
            for (t, c) in terms.iter_mut().zip(c) {
                t.push((c, w65536));
            }
            if axes == 3 {
                zs.push((corner >> 2) as u8);
            }
        }
    }
    if compare.is_some() {
        if unorm {
            return Ok(finish(unorm_filter(whole[0], bits)));
        }
        if image.format.kind == Kind::Unorm {
            m.open.insert("the last places of a filtered compare of a unorm image");
        }
        // (the weights are whole 256ths of whole 256ths and the compares 0 or 1: the sum is exact in an f32)
        return Ok(finish((sum[0] as f32).to_bits()));
    }
    if unorm {
        return Ok(whole.map(|s| unorm_filter(s, bits)));
    }
    // 32 and 16-bit floats: the chip's filter, specials and zeros included ([`float_lanes`])
    if float32 || half16 {
        if axes == 3 {
            // (each z slice an exact sum, the two rounded together on the larger one's 29-bit grid
            // ([`float_slices`]), then the 2-D rounding: 220,729 of 221,880 lanes of vol3d.py's probes,
            // about 125 real misses left; one exact sum of the eight fits 217,369)
            m.open.insert("the last places of a 3-D filter where its terms cancel");
        }
        return Ok(terms.each_ref().map(|t| float_lanes(t, half16, if axes == 3 { 24 } else { 16 }, &zs)));
    }
    m.open.insert("the last places of a filtered sample");
    Ok(sum.map(|v| ((v + v * super::num::nudge() * f64::from(f32::EPSILON)) as f32).to_bits()))
}

/// The faces of a cube: the axis each looks along, and the axes of its place s and t (D3D's layout;
/// gfx1036, builds\igpu-oracle\cubefit.py).
const FACES: [[[i64; 3]; 3]; 6] = [
    [[1, 0, 0], [0, 0, -1], [0, -1, 0]],
    [[-1, 0, 0], [0, 0, 1], [0, -1, 0]],
    [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
    [[0, -1, 0], [1, 0, 0], [0, 0, -1]],
    [[0, 0, 1], [1, 0, 0], [0, -1, 0]],
    [[0, 0, -1], [-1, 0, 0], [0, -1, 0]],
];

/// The texel one past an edge of a face of width `w`: the one on the next face its centre's direction
/// falls on. `None` at a corner, past two edges at once.
fn cube_neighbour(face: i64, i: i64, j: i64, w: i64) -> Option<[i64; 3]> {
    if (0..w).contains(&i) == (0..w).contains(&j) {
        return (0..w).contains(&i).then_some([i, j, face]);
    }
    let (base, [ma, s, t]) = (face - face % 6, FACES[(face % 6) as usize]);
    let (cs, ct) = (2 * i + 1 - w, 2 * j + 1 - w);
    let d: [i64; 3] = std::array::from_fn(|k| w * ma[k] + cs * s[k] + ct * t[k]);
    let ax = (0..3).max_by_key(|&k| d[k].abs())?;
    let g = FACES.iter().position(|f| f[0][ax] * d[ax] > 0)?;
    let [_, s2, t2] = FACES[g];
    let (m, dot) = (d[ax].abs(), |v: [i64; 3]| d.iter().zip(v).map(|(a, b)| a * b).sum::<i64>());
    let to = |p: i64| ((p + m) * w).div_euclid(2 * m);
    Some([to(dot(s2)), to(dot(t2)), base + g as i64])
}

/// A sample of a cube image at the place the title gives it: `s / 2|ma| + 1.5`, `t / 2|ma| + 1.5` and the
/// face's number (gfx1036, builds\igpu-oracle\cubeprobe.py and cubefit.py; the guide does not say):
/// the place on the face is the coordinate less 1 (the face's number below). A point sample stays on its face, held to its edges. A filter takes a texel past an
/// edge from the next face (all 1,371 lanes off a corner fit), unless the sampler's bit 28 keeps it on
/// its face; at a corner, where three faces meet, the missing texel's weight is shared out (below).
fn cube(m: &mut Machine, image: &Image, s: &Sampler, at: [f32; 3]) -> R<[u32; 4]> {
    let w = i64::from(image.size[0]);
    if image.size[1] != image.size[0] {
        return Err("a cube image whose faces are not square".to_owned());
    }
    if s.clamp != [2, 2, 2] {
        m.open.insert("a cube sample of a sampler that does not clamp to the edge");
    }
    if image.size[2] % 6 != 0 {
        return Err("a cube image whose layers are not whole cubes".to_owned());
    }
    // (the face's number is 8 times the cube's in an array and the face: the number cut down, NaN 0; the
    // cube held to the array, the face to 5. Face -1 is face 5 and 100 face 4: cubeprobe.py point)
    let n = if at[2].is_nan() { 0 } else { f64::from(at[2]).floor().clamp(-1e9, 1e9) as i64 };
    let face = n.div_euclid(8).clamp(0, i64::from(image.size[2] / 6) - 1) * 6 + n.rem_euclid(8).min(5);
    let x = [at[0], at[1]].map(|c| (f64::from(c) - 1.0) * w as f64);
    if x.iter().any(|x| x.is_nan() || x.abs() > 1e9) {
        m.open.insert("a sample at a coordinate that is no number or far outside");
        return Ok([0; 4]);
    }
    let edge = |i: i64| i.clamp(0, w - 1);
    if !s.linear {
        return image.picked(m, s, [edge(point_texel(x[0])), edge(point_texel(x[1])), face]);
    }
    if image.whole() {
        return Err("a filtered sample of whole numbers".to_owned());
    }
    let ((i, a), (j, b)) = (filter_place(x[0]), filter_place(x[1]));
    let corners = [(0, 0), (1, 0), (0, 1), (1, 1)];
    let mut texels = [None; 4];
    for (t, (di, dj)) in texels.iter_mut().zip(corners) {
        let at = if s.no_cube_wrap { Some([edge(i + di), edge(j + dj), face]) } else { cube_neighbour(face, i + di, j + dj, w) };
        *t = match at {
            Some(p) => Some(image.texel(m, p)?),
            None => None,
        };
    }
    // weights in 2^-32. At a corner, where three faces meet, the missing texel's weight goes 21846/65536
    // to the texel on the face (the one opposite it) and 21845/65536 to each texel past an edge
    // (builds\igpu-oracle\cubecorner9.py: least squares 21846.00, 21844.998, 21845.002; cubecorner10.py
    // under the f32 filter rule: 165 of 165 corner lanes; the plain mean fits 33)
    let (wa, wb) = ((a * 256.0) as u64, (b * 256.0) as u64);
    let mut weight = [(256 - wa) * (256 - wb), wa * (256 - wb), (256 - wa) * wb, wa * wb].map(|w| w << 16);
    if let Some(k) = texels.iter().position(Option::is_none) {
        if image.format.kind != Kind::Float || !image.format.bits.iter().all(|&b| b == 0 || b == 32) {
            // (R16F 202 of 246 corner lanes, R8 unorm 243 of 246, cubefmtfit*.py; every plain lane fits: the
            // halves' misses are 1 ulp where a tiny texel meets a large one)
            m.open.insert("the corner of a filtered cube sample of other than 32-bit floats");
        }
        let wc = weight[k] >> 16;
        weight[k] = 0;
        for (o, w) in weight.iter_mut().enumerate() {
            if o != k {
                *w += wc * if o == 3 - k { 21846 } else { 21845 };
            }
        }
    }
    let bits = image.format.bits;
    let small = bits.iter().all(|&b| b == 0 || (10..=16).contains(&b));
    if image.format.kind == Kind::Float && (small || bits.iter().all(|&b| b == 0 || b == 32)) {
        return Ok(std::array::from_fn(|ch| {
            let t: Vec<(u32, u64)> =
                texels.iter().zip(weight).filter(|&(_, w)| w > 0).filter_map(|(t, w)| t.map(|t| (t[ch], w))).collect();
            float_lanes(&t, small, 32, &[])
        }));
    }
    if image.format.kind == Kind::Unorm && matches!(bits[0], 8 | 16) && bits.iter().all(|&b| b == 0 || b == bits[0]) {
        // whole numbers as in [`unorm_filter`], the weights in 2^-32 taken to 65536ths with its multiple of 8
        // (8 x 2^16 here, a half to the even one)
        let full = f64::from((1u32 << bits[0]) - 1);
        return Ok(std::array::from_fn(|ch| {
            let s: u128 = texels
                .iter()
                .zip(weight)
                .filter_map(|(t, w)| t.map(|t| u128::from(w) * (f64::from(f32::from_bits(t[ch])) * full).round() as u128))
                .sum();
            let (q, r) = (s >> 19, s & ((1 << 19) - 1));
            let q = if r > 1 << 18 || (r == 1 << 18 && q & 1 == 1) { q + 1 } else { q };
            unorm_filter((q << 3) as u64, bits[0])
        }));
    }
    let mut sum = [0f64; 4];
    for (t, wt) in texels.iter().zip(weight) {
        for (s, c) in sum.iter_mut().zip(t.unwrap_or_default()) {
            *s += wt as f64 / 4_294_967_296.0 * f64::from(f32::from_bits(c));
        }
    }
    m.open.insert("the last places of a filtered sample");
    Ok(sum.map(|v| ((v + v * super::num::nudge() * f64::from(f32::EPSILON)) as f32).to_bits()))
}

#[test]
fn a_cube_filter_takes_the_next_faces_texels() {
    // the chip (cubeprobe.py, width 8): past +X's left edge is +Z's right column, the same row; past its
    // right edge -Z's left column; past its top +Y's right column; past its bottom -Y's right column
    assert_eq!(cube_neighbour(0, -1, 3, 8), Some([7, 3, 4]));
    assert_eq!(cube_neighbour(0, 8, 3, 8), Some([0, 3, 5]));
    assert_eq!(cube_neighbour(0, 3, -1, 8), Some([7, 4, 2]));
    assert_eq!(cube_neighbour(0, 3, 8, 8), Some([7, 3, 3]));
    assert_eq!(cube_neighbour(6, -1, 3, 8), Some([7, 3, 10]), "the second cube of an array");
    assert_eq!(cube_neighbour(0, -1, -1, 8), None, "a corner");
    assert_eq!(cube_neighbour(0, 2, 5, 8), Some([2, 5, 0]));
    assert_ne!(cube_neighbour(0, 3, -1, 8), Some([3, 7, 2]), "planted: the plain row of the next face must differ");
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

/// The measured rules, each with a planted wrong rule that must give another answer at the same place.
#[test]
fn places_snap_to_256ths_as_the_chip_does() {
    // Point samples: just under an edge takes the upper texel (chip: u = -3.001953125/64 -> texel 61 of 64).
    assert_eq!(point_texel(-3.001953125), -3);
    assert_eq!(point_texel(60.999), 61);
    assert_eq!(point_texel(60.997), 60);
    assert_ne!((-3.001953125f64).floor() as i64, point_texel(-3.001953125), "planted: a plain floor must differ");
    // Filters: a half 256th goes to the even one, on both sides of 0.
    assert_eq!(filter_place(0.5 + 1.5 / 256.0), (0, 2.0 / 256.0));
    assert_eq!(filter_place(0.5 + 2.5 / 256.0), (0, 2.0 / 256.0));
    assert_eq!(filter_place(0.5 - 0.5 / 256.0), (0, 0.0));
    assert_eq!(filter_place(0.5 - 1.5 / 256.0), (-1, 254.0 / 256.0));
    let up = |x: f64| ((x - 0.5) * 256.0 + 0.5).floor();
    assert_ne!(up(0.5 + 2.5 / 256.0), 2.0, "planted: halves up must differ");
}

/// The compare of a compare sample: `value OP texel`, `None` for a format that does not compare.
/// Only two formats compare (gfx1036, builds\igpu-oracle\cmpprobe.py; the guide does not say):
/// 32_FLOAT: denormals on either side count as 0, then the floats are compared.
/// 16_UNORM: the value is held to 0..1 (NaN: 0), made a 16-bit unorm to the nearest (the one tie a float
/// can make, 0.5, goes up) and compared with the texel's number.
/// R8 unorm and RG32F give 0 for every compare, ALWAYS too, and RG32F a whole 1 for a 1 select: not
/// understood, so the caller marks it, with the 0 the chip gave.
fn depth_compare(func: u32, kind: Kind, bits: [u32; 4], value: f32, raw: u32) -> Option<bool> {
    let flush = |x: f32| if x.is_subnormal() { 0.0 } else { x };
    let (value, t) = match (kind, bits) {
        (Kind::Float, [32, 0, 0, 0]) => (f64::from(flush(value)), f64::from(flush(f32::from_bits(raw)))),
        (Kind::Unorm, [16, 0, 0, 0]) => {
            let v = if value.is_nan() { 0.0 } else { f64::from(value).clamp(0.0, 1.0) };
            ((v * 65535.0 + 0.5).floor(), (f64::from(f32::from_bits(raw)) * 65535.0).round())
        }
        _ => return None,
    };
    Some(match func {
        0 => false,
        1 => value < t,
        2 => value == t,
        3 => value <= t,
        4 => value > t,
        5 => value != t,
        6 => value >= t,
        _ => true,
    })
}

/// Cases the chip gave (cmpprobe.py), each with a planted plain compare that must answer otherwise.
#[test]
fn compares_as_the_chip_does() {
    let f = |func, value: f32, texel: f32| depth_compare(func, Kind::Float, [32, 0, 0, 0], value, texel.to_bits()).unwrap();
    let u = |func, value: f32, texel: u16| depth_compare(func, Kind::Unorm, [16, 0, 0, 0], value, (f32::from(texel) / 65535.0).to_bits()).unwrap();
    // the value on the left; NaN compares false; ALWAYS is true even for NaN
    assert!(f(1, 0.5, 1.0) && !f(1, 0.5, 0.5) && f(3, 0.5, 0.5) && !f(1, f32::NAN, 1.0) && f(7, f32::NAN, f32::NAN));
    // a denormal texel is 0: 0 < 1e-40 is false on the chip
    assert!(!f(1, 0.0, 1e-40) && f(2, 1e-40, 0.0));
    assert!(0.0f32 < 1e-40, "planted: an unflushed compare must differ");
    // 16_UNORM: 0.25 is the texel 16384; 2.0 is held to 1; NaN is 0
    assert!(u(2, 0.25, 16384) && u(3, 2.0, 65535) && u(3, f32::NAN, 0) && !u(5, 0.5, 32768));
    assert!(0.25f32 != 16384.0 / 65535.0, "planted: a float compare must differ");
    assert_eq!(depth_compare(7, Kind::Unorm, [8, 0, 0, 0], 0.5, 0), None, "R8 does not compare");
}
