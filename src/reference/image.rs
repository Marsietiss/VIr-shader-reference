//! Images: loads, stores and samples.
//!
//! The descriptor's fields are the guide's image resource (T#) and sampler (S#) tables, as the
//! public register files of the open drivers for this family name them. Where a texel lies is [`Layout`]'s:
//! rows and the tilings that do not hang on a chip's memory pipes, with mip levels and array views. Tilings
//! that do, colour compression, partial residency, several samples a texel and anisotropic filters are refused by name.

use std::ops::Range;
use std::rc::Rc;

use super::formats::{Format, Kind, Packed};
use super::layout::Layout;
use super::level::{Levels, Pick};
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
    /// The same of one 64-bit whole number a texel, two dwords of one: an atomic of 64 bits takes it.
    Wide(u8),
    /// A buffer read by index, and the bytes of a record the instruction reaches.
    Records(u32),
    /// One read by byte; by a format; through scalars.
    Raw,
    Typed,
    Constants,
}

/// What the image instruction `name` with its data mask and dimension takes its view for.
pub fn wanted(name: &str, dmask: u8, dim: u8) -> Wanted {
    match name.strip_prefix("image_atomic_") {
        Some("cmpswap" | "fcmpswap") if dmask == 15 => Wanted::Wide(dim),
        Some(op) if dmask == 3 && !op.ends_with("cmpswap") => Wanted::Wide(dim),
        Some(_) => Wanted::Counts(dim),
        None => Wanted::Image(dim),
    }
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
        ("wide", Some(dim)) => Wanted::Wide(dim as u8),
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
        Wanted::Wide(dim) => format!("wide {dim}"),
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

/// The address of an image of four 32-bit floats a texel (a made-up one's) that a compare sample reads: no
/// device compares that format, so its test means nothing until the image is one of 32_FLOAT.
pub fn compared(error: &str) -> Option<u64> {
    let (_, rest) = error.split_once("the image at ")?;
    rest.split_once(" of four floats is compared")?.0.parse().ok()
}

/// An image descriptor, at one of its levels.
#[derive(Clone)]
struct Image {
    base: u64,
    format: Format,
    /// The level's width, height, and depth or array layers.
    size: [u32; 3],
    /// The same of the image's largest level.
    full: [u32; 3],
    /// The view's first layer and first level, and its levels.
    layer: u32,
    first: u32,
    levels: u32,
    /// The level, counted from the image's largest.
    level: u32,
    layout: Rc<Layout>,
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

impl Shape {
    fn of(d: &[u32]) -> R<Shape> {
        Ok(match d[3] >> 28 {
            8 => Shape::D1,
            9 => Shape::D2,
            10 => Shape::D3,
            11 => Shape::Cube,
            13 => Shape::D2Array,
            t => return Err(format!("an image descriptor of type {t}")),
        })
    }

    /// The axes a filter goes along.
    fn axes(self) -> usize {
        match self {
            Shape::D1 => 1,
            Shape::D3 => 3,
            _ => 2,
        }
    }

    /// The size the descriptor `d` gives an image of this shape.
    fn size(self, d: &[u32]) -> [u32; 3] {
        [
            (d[1] >> 30 | (d[2] & 0xfff) << 2) + 1,
            if self == Shape::D1 { 1 } else { (d[2] >> 14 & 0xffff) + 1 },
            if matches!(self, Shape::D3 | Shape::D2Array | Shape::Cube) { (d[4] & 0x1fff) + 1 } else { 1 },
        ]
    }

    /// The coordinates an instruction of dimension `dim` gives for an image at `base`.
    fn coords(self, dim: u8, base: u64) -> R<usize> {
        match (dim, self) {
            (0, Shape::D1) => Ok(1),
            (1, Shape::D2) => Ok(2),
            (2, Shape::D3) | (3, Shape::Cube) | (5, Shape::D2Array) => Ok(3),
            (d, k) => Err(format!("the image at {base} is reached through dimension {d}, a {k:?} one")),
        }
    }
}

fn base(d: &[u32]) -> u64 {
    (u64::from(d[0]) | u64::from(d[1] & 0xff) << 32) << 8
}

impl Image {
    fn of(d: &[u32]) -> R<Image> {
        let field = |w: usize, b: Range<u32>| d[w] >> b.start & ((1u64 << (b.end - b.start)) - 1) as u32;
        let kind = Shape::of(d)?;
        if field(6, 21..22) != 0 {
            return Err("a compressed image".to_owned());
        }
        let format = Format::image(field(1, 20..29))?;
        let (first, last, most) = (field(3, 12..16), field(3, 16..20), field(5, 4..8));
        if last > most || first > last {
            return Err(format!("an image view of the levels {first} to {last} of {}", most + 1));
        }
        let (mut full, layer) = (kind.size(d), field(4, 16..29));
        // (the descriptor names an array's last layer, not their number)
        if matches!(kind, Shape::D2Array | Shape::Cube) {
            full[2] = full[2].checked_sub(layer).filter(|&n| n > 0).ok_or("an image view that begins behind its last layer")?;
        } else if layer != 0 {
            return Err("a first layer of an image that is no array".to_owned());
        }
        if kind == Shape::Cube && full[1] != full[0] {
            return Err("a cube image whose faces are not square".to_owned());
        }
        if kind == Shape::Cube && full[2] % 6 != 0 {
            return Err("a cube image whose layers are not whole cubes".to_owned());
        }
        let blocks = [full[0].div_ceil(format.side()), full[1].div_ceil(format.side()), full[2]];
        let layout = Layout::new(field(3, 20..25), format.size() as u32, blocks, most + 1, kind == Shape::D3)?;
        let image = Image {
            base: base(d),
            format,
            size: full,
            full,
            layer,
            first,
            levels: last - first + 1,
            level: first,
            layout: Rc::new(layout),
            kind,
            select: std::array::from_fn(|k| d[3] >> (3 * k) & 7),
        };
        Ok(image.at(0))
    }
    /// The image at the view's level `n`.
    fn at(&self, n: u32) -> Image {
        let level = self.first + n;
        let less = |x: u32| (x >> level).max(1);
        let [w, h, d] = self.full;
        Image { size: [less(w), if self.kind == Shape::D1 { 1 } else { less(h) }, if self.kind == Shape::D3 { less(d) } else { d }], level, ..self.clone() }
    }
    /// The byte place of a texel (of a block-compressed one its block's), `None` outside the image.
    fn place(&self, at: [i64; 3]) -> Option<u64> {
        if at.iter().zip(self.size).any(|(&a, n)| a < 0 || a >= i64::from(n)) {
            return None;
        }
        let [x, y, z] = at.map(|a| a as u32);
        let side = self.format.side();
        Some(self.base + self.layout.place(self.level, [x / side, y / side, z + self.layer]))
    }
    /// The four components at a place inside.
    fn read(&self, m: &mut Machine, place: u64, at: [i64; 3]) -> R<[Option<u32>; 4]> {
        let bytes = (0..self.format.size() as u64).map(|k| m.mem.read(place + k, 1).map(|b| b as u8)).collect::<R<Vec<_>>>()?;
        Ok(self.format.read_at(&bytes, (at[1] % 4 * 4 + at[0] % 4) as usize))
    }
    /// A texel's four components after the descriptor's select; zeros outside.
    fn texel(&self, m: &mut Machine, at: [i64; 3]) -> R<[u32; 4]> {
        let Some(place) = self.place(at) else {
            // (0, but a select of 1 stays 1: gfx1036, imgop2.py)
            return Ok(self.select.map(|s| if s == 1 { self.format.one() } else { 0 }));
        };
        let c = self.read(m, place, at)?;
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
    /// zero of its sign, where a load passes both on (gfx1036, seven formats: chip/nanimg.py;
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
    /// chip/cmpprobe.py; the value on the left: `value < texel` for less). Outside the image it is
    /// compared with the sampler's border, white (a shadow map's: all beyond it is lit) or black; the chip was not asked.
    fn compared(&self, m: &mut Machine, s: &Sampler, at: [i64; 3], value: f32) -> R<f64> {
        let raw = if at.contains(&-1) {
            m.open.insert("the border of a compare sample");
            let border: f32 = if s.border == 2 { 1.0 } else { 0.0 };
            border.to_bits()
        } else {
            let Some(place) = self.place(at) else { return Ok(0.0) };
            self.read(m, place, at)?[0].unwrap_or(0)
        };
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

/// A sampler descriptor.
struct Sampler {
    clamp: [u32; 3],
    /// Whether it filters: where the image is magnified, and where not. `linear` is the one in use ([`Sampler::by`]).
    filters: [bool; 2],
    linear: bool,
    /// Whether it takes several places along a footprint's long axis. Only a level made of slopes asks for it: with
    /// one the program gives, and in a gather, an anisotropic filter is a plain one (gfx1036, viewcases.py steps).
    long: bool,
    pick: Pick,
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
        if d[2] >> 26 & 3 == 3 {
            return Err("a sampler of mip filter 3".to_owned());
        }
        let border = d[3] >> 30;
        if clamp.contains(&BORDER) && border == 3 {
            return Err("a border colour from the table".to_owned());
        }
        Ok(Sampler { clamp, filters: [mag & 1 == 1, min & 1 == 1], long: (mag > 1 || min > 1) && d[0] >> 9 & 7 > 0, linear: mag & 1 == 1, pick: Pick::of(d), border, compare: d[0] >> 12 & 7, no_cube_wrap: d[0] >> 28 & 1 == 1 })
    }
}

impl Sampler {
    /// The levels a sample whose level is `held` (in 256ths, under the sampler's limits) reads, with weights in
    /// 256ths, and the filter it takes there: the magnifying one up to level 0. A gather takes the nearest level
    /// alone (gfx1036, viewcases.py levels). None: the view has no level the image lets be read.
    fn by(&mut self, held: i32, levels: &Levels, gather: bool) -> Vec<(u32, u64)> {
        let Some(at) = self.pick.read(held, levels) else { return Vec::new() };
        self.linear = self.filters[usize::from(held > 0)];
        let at = if gather { at + 128 >> 8 << 8 } else { at };
        let (n, part) = ((at >> 8) as u32, (at & 255) as u64);
        if part == 0 { vec![(n, 256)] } else { vec![(n, 256 - part), (n + 1, part)] }
    }
}

/// What a sample's or a gather's name says.
#[derive(Default)]
struct Form {
    gather: bool,
    /// The level comes with the coordinates; it is the first one; the lanes' steps give it, held from below.
    level: bool,
    zero: bool,
    least: bool,
    offsets: bool,
    bias: bool,
    compare: bool,
    slopes: bool,
    /// `_g16`: the slopes are halves (without it they stay whole beside 16-bit coordinates: gfx1036, a16probe.py).
    halves: bool,
}

impl Form {
    fn of(name: &str) -> Option<Form> {
        let (gather, rest) = match name.strip_prefix("image_gather4") {
            Some(rest) => (true, rest),
            None => (false, name.strip_prefix("image_sample")?),
        };
        let mut f = Form { gather, ..Form::default() };
        for part in rest.split('_').skip(1) {
            match part {
                "o" => f.offsets = true,
                "b" => f.bias = true,
                "c" => f.compare = true,
                "d" | "cd" => f.slopes = true,
                "g16" => f.halves = true,
                "l" => f.level = true,
                "lz" => f.zero = true,
                "cl" => f.least = true,
                _ => return None,
            }
        }
        Some(f)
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
    // (coordinates in halves beside whole slopes, and the other way round: the decoder counts those registers otherwise)
    if match Form::of(name) {
        Some(f) => f.slopes && *a16 != f.halves,
        None => *a16 && !matches!(name, "image_load" | "image_store"),
    } {
        return Err(format!("16-bit coordinates of {name}"));
    }
    let Operand::Scalar { code, dwords: 8 } = *rsrc else { return Err("an image descriptor of four dwords".to_owned()) };
    let on = m.on(w);
    if on.is_empty() {
        return Ok(());
    }
    let words = &w.s[usize::from(code)..usize::from(code) + 8];
    if let Some(e) = ask(words, name, wanted(name, *dmask, *dim)) {
        return Err(e);
    }
    if name == "image_get_lod" {
        return get_lod(w, &on, &words.to_vec(), fields);
    }
    let image = Image::of(words)?;
    let coords = image.kind.coords(*dim, image.base)?;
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
        // gfx1036 (chip/atomprobe.py, R32 uint and sint): as a buffer atomic on the texel, lane
        // after lane; with glc the texel's value before; outside the image nothing is changed and 0 comes back.
        if !*unorm {
            return Err("an image atomic of normalised coordinates".to_owned());
        }
        // (the instruction says what the bits are, the format does not: gfx1036, imgop2.py)
        // The mask counts the dwords: one for 32 bits, two for 64, twice that with a value to compare with. The
        // 64 bits are one number (a depth over a colour, whose greatest wins), not two, and go as a buffer's do.
        let compared = op.ends_with("cmpswap");
        let wide = match (compared, *dmask) {
            (false, 1) | (true, 3) => false,
            (false, 3) | (true, 15) => true,
            _ => return Err(format!("the data mask {dmask:#x} of an image atomic")),
        };
        if image.format.bits != [32, if wide { 32 } else { 0 }, 0, 0] {
            return Err(format!("an image atomic of {} dword(s) on a format of other texels", 1 + u8::from(wide)));
        }
        let n = 1 + usize::from(wide);
        for &l in &on {
            let value = |w: &Wave, r: usize| u64::from(w.vreg(r)[l]) | if wide { u64::from(w.vreg(r + 1)[l]) << 32 } else { 0 };
            let (x, compare) = (value(w, to), if compared { value(w, to + n) } else { 0 });
            let old = match image.place(places(w, l)) {
                Some(p) => super::run::atomic_at(m.mem, p, op, wide, x, compare)?,
                None => 0,
            };
            if cache.glc {
                (0..n).for_each(|k| put(w, to + k, l, (old >> (32 * k)) as u32));
            }
        }
        return Ok(());
    }
    let mut out: Vec<(usize, [u32; 4])> = Vec::with_capacity(on.len());
    let mut filtered = false;
    match name {
        "image_load" | "image_load_mip" | "image_store" | "image_store_mip" if !*unorm => return Err("an image load of normalised coordinates".to_owned()),
        "image_load" => {
            for &l in &on {
                out.push((l, image.texel(m, places(w, l))?));
            }
        }
        // (the level comes last; one the view has not reads as outside)
        "image_load_mip" => {
            for &l in &on {
                let level = w.vreg(regs[coords])[l];
                out.push((l, if level < image.levels { image.at(level).texel(m, places(w, l))? } else { image.texel(m, [-1; 3])? }));
            }
        }
        // The level comes in the first register; the image's width, height, depth or layers, and levels
        // come back as whole numbers; 0 for an axis the image does not have, and for all of a level it does
        // not have (gfx1036, imgop2.py).
        "image_get_resinfo" => {
            for &l in &on {
                let (level, n) = (w.vreg(regs[0])[l], image.levels);
                if level >= n {
                    out.push((l, [0, 0, 0, n]));
                    continue;
                }
                let [x, y, z] = image.at(level).size;
                out.push((l, match image.kind {
                    Shape::D1 => [x, 0, 0, n],
                    Shape::D2 => [x, y, 0, n],
                    _ => [x, y, z, n],
                }));
            }
        }
        // (a component left out is 0; the view's selects as a formatted buffer store's: gfx1036, imgop2.py)
        "image_store" | "image_store_mip" => {
            if image.format.packed != Packed::Plain {
                return Err("an image store to a format of blocks, sRGB or one exponent".to_owned());
            }
            let (from, sure) = image.format.sources(image.select);
            if !sure {
                m.open.insert("what an image store makes of these selects");
            }
            for &l in &on {
                let mut c = [0; 4];
                let mut r = 0;
                for (k, c) in c.iter_mut().enumerate() {
                    if dmask >> k & 1 == 1 {
                        *c = if *d16 { image.format.widen(w.vreg(to + r / 2)[l] >> (16 * (r % 2)) & 0xffff) } else { w.vreg(to + r)[l] };
                        r += 1;
                    }
                }
                let bytes = image.format.write(from.map(|s| match s {
                    Ok(r) => c[r],
                    Err(1) => image.format.one(),
                    Err(_) => 0,
                }));
                let level = if name == "image_store_mip" { w.vreg(regs[coords])[l] } else { 0 };
                if let Some(p) = (level < image.levels).then(|| image.at(level)).and_then(|i| i.place(places(w, l))) {
                    for (k, b) in bytes.into_iter().enumerate() {
                        m.mem.write(p + k as u64, 1, b.into())?;
                    }
                }
            }
            return Ok(());
        }
        _ if Form::of(name).is_some() => {
            let f = Form::of(name).unwrap_or_default();
            let Some(Operand::Scalar { code, .. }) = *sampler else { return Err("a sampler outside the scalars".to_owned()) };
            let mut s = Sampler::of(&w.s[usize::from(code)..usize::from(code) + 4])?;
            let levels = Levels::of(words);
            if *unorm {
                return Err("a sample of unnormalised coordinates".to_owned());
            }
            if s.long && !f.zero && !f.level {
                return Err("an anisotropic filter along slopes".to_owned());
            }
            filtered = s.filters == [true; 2] && !f.gather && image.format.kind == Kind::Float && image.format.bits.iter().all(|&b| b < 32);
            // (halves: the coordinates two to a register, the lower first; offsets, bias and compare value keep one each.
            // gfx1036, a16probe.py: the same bits as with the same numbers whole)
            // The registers in order: texel offsets (six bits with a sign for each axis, a byte apart), the level's
            // bias, the compare value, the slopes, the coordinates, the level or its clamp. With one level the
            // bias, the slopes and the level choose nothing (gfx1036, chip/imgop.py).
            let slopes = match image.kind {
                Shape::D1 => 2,
                Shape::D3 => 6,
                _ => 4,
            };
            let value = usize::from(f.offsets) + usize::from(f.bias);
            let changes = slopes / 2;
            // (two directions, each from a register of its own)
            let slopes = if f.halves { 2 * (slopes / 2_usize).div_ceil(2) } else { slopes };
            let first = value + usize::from(f.compare) + if f.slopes { slopes } else { 0 };
            if f.compare && image.kind != Shape::Cube && image.format.kind == Kind::Float && image.format.bits == [32; 4] {
                return Err(format!("the image at {} of four floats is compared", image.base));
            }
            for &l in &on {
                let by = if f.offsets { w.vreg(regs[0])[l] } else { 0 };
                let by = [0, 8, 16].map(|s| i64::from((by >> s << 26) as i32 >> 26));
                let compare = f.compare.then(|| f32::from_bits(w.vreg(regs[value])[l]));
                // (number `k` of those that begin at register `from`: whole, or two to a register)
                let number = |l: usize, from: usize, k: usize, halves: bool| {
                    if halves {
                        let half = w.vreg(regs[from + k / 2])[l] >> (16 * (k % 2)) & 0xffff;
                        return f32::from_bits(num::round(num::value(half.into(), num::F16, false), num::F32, 0, false) as u32);
                    }
                    f32::from_bits(w.vreg(regs[from + k])[l])
                };
                let coordinates = |l: usize| -> [f32; 3] { std::array::from_fn(|k| if k < coords { number(l, first, k, *a16) } else { 0.0 }) };
                let at = coordinates(l);
                // The level before the limits, in 256ths.
                let steps = |at: [[f32; 3]; 2]| s.pick.raw(at, image.full, image.kind == Shape::D3, &levels);
                let mut raw = if f.zero {
                    s.pick.asked(0.0)
                } else if f.level {
                    s.pick.asked(number(l, first, coords, *a16))
                } else if f.slopes {
                    let each = |d: usize| std::array::from_fn(|k| if k < changes { number(l, value + usize::from(f.compare) + if f.halves { d * changes.div_ceil(2) } else { d * changes }, k, f.halves) } else { 0.0 });
                    steps([each(0), each(1)])
                } else {
                    let quad = l & !3;
                    steps(changes_of(image.kind, [0, 1, 2].map(|k| coordinates(quad + k))))
                }
                .unwrap_or(LEAST);
                if f.bias {
                    raw = raw.saturating_add(s.pick.near(number(l, usize::from(f.offsets), 0, false)));
                }
                // (the lane's own least level comes behind the sampler's limits: viewcases.py steps)
                raw = s.pick.held(raw);
                if f.least {
                    raw = raw.max(s.pick.near(number(l, first, coords, *a16)));
                }
                let read = s.by(raw, &levels, f.gather);
                let read: Vec<(Image, u64)> = read.into_iter().map(|(n, weight)| (image.at(n), weight)).collect();
                let Some((one, _)) = read.first() else {
                    m.open.insert("a sample of a view none of whose levels may be read");
                    out.push((l, image.texel(m, [-1; 3])?));
                    continue;
                };
                let got = if f.gather { gather(m, one, &s, at, by, *dmask, compare)? } else { sample(m, &read, &s, at, by, compare)? };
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
            // (what a filter makes of halves goes to the nearest; all else as a load: gfx1036, imgop2.py)
            let half = if filtered { num::round(num::value(c[k].into(), num::F32, false), num::F16, 0, false) as u32 } else { image.format.narrow(c[k]) };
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

/// The level a sample of these coordinates reads (component 0, counted from the view's first), and the one
/// its steps and the sampler's bias give before any limit (component 1, a signed byte and 8 bits). Nothing
/// of the image is read. The quad's lanes count even where EXEC leaves them out (gfx1036, lod63.py).
fn get_lod(w: &mut Wave, on: &[usize], d: &[u32], fields: &Fields) -> R<()> {
    let Fields::Image { data, addr, sampler, dmask, dim, unorm, d16, .. } = fields else { return Err("no image instruction".to_owned()) };
    let Some(Operand::Scalar { code, .. }) = *sampler else { return Err("a sampler outside the scalars".to_owned()) };
    let s = &w.s[usize::from(code)..usize::from(code) + 4];
    let (pick, levels) = (Pick::of(s), Levels::of(d));
    let kind = Shape::of(d)?;
    let coords = kind.coords(*dim, base(d))?;
    if *unorm || *d16 {
        return Err("a level of unnormalised coordinates or in halves".to_owned());
    }
    let mut size = kind.size(d);
    if s[0] >> 15 & 1 == 1 {
        size = [1; 3];
    }
    let mut regs = Vec::new();
    for a in addr {
        let (r, n) = vgpr(Some(*a))?;
        regs.extend(r..r + usize::from(n));
    }
    let to = vgpr(Some(*data))?.0;
    let got: Vec<[u32; 4]> = on
        .iter()
        .map(|&l| {
            let lane = |l: usize| -> [f32; 3] { std::array::from_fn(|k| if k < coords { f32::from_bits(w.vreg(regs[k])[l]) } else { 0.0 }) };
            let steps = changes_of(kind, [0, 1, 2].map(|n| lane((l & !3) + n)));
            let raw = pick.raw(steps, size, kind == Shape::D3, &levels).unwrap_or(0);
            let read = pick.limited(raw, &levels).unwrap_or(0);
            [read, i32::from(raw as i16), 0, 0].map(|x| (x as f32 / 256.0).to_bits())
        })
        .collect();
    for (&l, c) in on.iter().zip(got) {
        for (n, k) in (0..4).filter(|k| dmask >> k & 1 == 1).enumerate() {
            put(w, to + n, l, c[k]);
        }
    }
    Ok(())
}

/// No level at all: what steps of nothing give, below every limit.
const LEAST: i32 = i32::MIN / 2;

/// What the coordinates change by from a quad's first lane to the one right of it and to the one below.
fn changes_of(kind: Shape, lanes: [[f32; 3]; 3]) -> [[f32; 3]; 2] {
    // (on a cube held to the face first: gfx1036, lod69.py)
    let held = |c: f32| if c.is_nan() { 1.0 } else { c.clamp(1.0, 2.0) };
    let [mine, right, below] = lanes.map(|c| if kind == Shape::Cube { [held(c[0]), held(c[1]), c[2]] } else { c });
    [right, below].map(|mut to| {
        if kind == Shape::Cube {
            [to[0], to[1]] = unfold(face(mine[2]), face(to[2]), [to[0], to[1]]);
        }
        std::array::from_fn(|k| to[k] - mine[k])
    })
}

/// `MODEL_PLACE=card` (tests; unset: the rules below): a sample's place as the RTX 5080
/// takes it (measured, `emit/filter_probe_tests.rs`), to ask whether a difference from this
/// card is its place alone. It is not the console's rule.
fn card_place() -> bool {
    static CARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CARD.get_or_init(|| std::env::var("MODEL_PLACE").is_ok_and(|v| v == "card"))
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

/// A coordinate as the chip takes it (gfx1036, pl.py and imgop3.py): a NaN is 0; one that repeats counts from its own
/// image on (an infinity 0); any other far outside is held there.
fn tame(u: f32, clamp: u32) -> f64 {
    match u {
        u if u.is_nan() => 0.0,
        u if clamp > 1 => f64::from(u).clamp(-1e5, 1e5),
        u if u.is_infinite() => 0.0,
        u => f64::from(u) % 2.0,
    }
}

/// The lower texel on each axis and the weight of the next one, in 256ths.
fn footprint(image: &Image, s: &Sampler, at: [f32; 3], axis: usize) -> (i64, f64) {
    let x = tame(at[axis], s.clamp[axis]) * f64::from(image.size[axis]);
    if card_place() {
        let fixed = ((cut(at[axis]) * f64::from(image.size[axis]) - 0.5) * 256.0 + 0.5).floor();
        return ((fixed / 256.0).floor() as i64, fixed.rem_euclid(256.0) / 256.0);
    }
    // The guide gives a filter's weights eight bits and does not say how the place is rounded to
    // them: the exact place to the nearest 256th, a half to the even one, at every width and on
    // both sides of 0 (gfx1036: chip/texwidth.py, widths 2 to 16384; teximg.py place).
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
/// chip/unormrule7.py (222,208 lanes, R8/RGBA8, one and two axes) and unorm16rule.py
/// (217,088, R16); the guide does not say.
pub(super) fn unorm_filter(s: u64, bits: u32) -> u32 {
    let lo = s >> 3 << 3;
    let s = if s - lo > 4 || (s - lo == 4 && lo >> 3 & 1 == 1) { lo + 8 } else { lo };
    // (fields of five and six bits keep ten and twelve bits below the point of it, cut: viewcases.py formats)
    let s = match bits {
        5 => s >> 6 << 6,
        6 => s >> 4 << 4,
        _ => s,
    };
    copies(s, 16, bits)
}

/// `s` in 2^-`below` of a field of `bits`, divided by the field's largest number.
fn copies(s: u64, below: u32, bits: u32) -> u32 {
    let (mut v, mut shift) = (0u64, 34 - i64::from(below) - i64::from(bits));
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

/// gfx1036's filter takes up to four texels a pass: a 2-D filter is one pass, a 3-D one a pass for each
/// slice, a cube's corner four ([`four`]). Within a pass the sum of texel x weight is exact. This is how
/// floats add the passes up (`sums`, [`float_sum`]): the running sum keeps 34 bits below the leading bit of
/// the largest pass so far, what falls below is floored (toward -infinity); a carry past that bit moves it
/// up one; a sum of 0 starts anew. At the end 28 bits below it are kept (a half to the even one), then the f32.
/// Nothing is normalised in between: terms that cancel leave a coarse result. No lane differs:
/// chip/accu.py (56,000 corner texels of cancelling triples), f4.py (32,768 3-D samples),
/// f7.py (22,702 filtered corners), floatsum3.py (655,360 2-D). The guide does not say.
fn passes(sums: &[[u64; 5]], wbits: i32) -> u32 {
    let (mut s, mut top) = (0i64, 0i32);
    for &x in sums {
        let Some((n, t)) = head(x) else { continue };
        if s == 0 {
            (s, top) = (n, t);
            continue;
        }
        let high = top.max(t);
        s = (s >> (high - top).min(63)) + (n >> (high - t).min(63));
        top = high;
        if s.unsigned_abs() >> 35 != 0 {
            s >>= 1;
            top += 1;
        }
    }
    let (q, rest) = (s >> 6, s & 63);
    let q = if rest > 32 || (rest == 32 && q & 1 == 1) { q + 1 } else { q };
    ((q as f64 * 2f64.powi(top - 28 - 149 - wbits)) as f32).to_bits()
}

/// A sum floored to 34 bits below its leading bit, and that bit's place; `None` for 0.
fn head(x: [u64; 5]) -> Option<(i64, i32)> {
    let top = len320(x) - 1;
    if top < 0 {
        return None;
    }
    let lo = top - 34;
    // (two's complement: cutting the low bits off floors)
    let bits = |i: i32| -> u64 {
        let (limb, off) = (i.div_euclid(64), i.rem_euclid(64));
        let at = |k: i32| if k < 0 { 0 } else { x.get(k as usize).copied().unwrap_or(if x[4] >> 63 == 1 { u64::MAX } else { 0 }) };
        at(limb) >> off | if off > 0 { at(limb + 1) << (64 - off) } else { 0 }
    };
    Some((bits(lo) as i64, top))
}

/// The same for unorm texels: each pass's sum (texel x weight in 2^-`wbits`) is rounded to 19 bits below the
/// point, a half to the even one, and the passes' sum goes through [`unorm_filter`]. No lane differs:
/// f9.py (3,028 R8 corners), f10.py (9,216 3-D samples of R8, RGBA8 and R16), f11.py (3,029 R16 corners).
fn unorm_passes(sums: &[i64], wbits: u32, bits: u32) -> u32 {
    let s = if wbits <= 19 { sums.iter().sum::<i64>() << (19 - wbits) >> 3 } else { nearest(sums.iter().map(|&x| nearest(x, wbits - 19)).sum(), 6) << 3 };
    unorm_filter(s.unsigned_abs(), bits) | if s < 0 { 1 << 31 } else { 0 }
}

/// `x` without its last `d` bits, to the nearest, a half to the even one.
fn nearest(x: i64, d: u32) -> i64 {
    let a = x.unsigned_abs();
    let (q, rest, half) = (a >> d, a & ((1 << d) - 1), 1u64 << d >> 1);
    let q = if d > 0 && (rest > half || (rest == half && q & 1 == 1)) { q + 1 } else { q } as i64;
    if x < 0 { -q } else { q }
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

/// The length in bits of the magnitude of a 320-bit two's complement number (0 for 0).
fn len320(x: [u64; 5]) -> i32 {
    let mut x = x;
    if x[4] >> 63 == 1 {
        negate(&mut x);
    }
    (0..5).rev().find(|&i| x[i] != 0).map_or(0, |i| i as i32 * 64 + 64 - x[i].leading_zeros() as i32)
}

/// gfx1036's filter of 32 or 16-bit float texels (`terms`: f32 texel bits, weight in 65536ths, weights
/// above 0 only, in 2^-`wbits`), from chip/blendspec.py, floatdenorm.py and the floatw2d.py probes:
/// a NaN, or +inf with -inf, among the texels gives 0xffc00000; else an infinity gives itself. An f32
/// denormal texel counts as 0 (floatw2d 0:3f7565c0 3:80011111: flushed 65,536 of 65,536, kept misses
/// the 201 lanes where it decides a 29-bit tie); a half's denormal is a normal f32 and stays. Halves
/// are aligned first, each pass alone ([`halves_aligned`]). The sum by [`passes`]; a result below 2^-126 is +0,
/// and so is a zero sum (all texels -0: +0 at every weight but a lone texel of full weight, -0).
fn float_lanes(groups: &[Vec<(u32, u64)>], half: bool, wbits: i32) -> u32 {
    let t: Vec<(u32, u64)> = groups.concat();
    let nan = t.iter().any(|&(b, _)| b & 0x7fff_ffff > 0x7f80_0000);
    let (up, down) = (t.iter().any(|&(b, _)| b == 0x7f80_0000), t.iter().any(|&(b, _)| b == 0xff80_0000));
    if nan || (up && down) {
        return 0xffc0_0000;
    }
    if up || down {
        return if up { 0x7f80_0000 } else { 0xff80_0000 };
    }
    if let [(0x8000_0000..=0x807f_ffff, _)] = t[..] {
        return 0x8000_0000;
    }
    let flush = |&(b, w): &(u32, u64)| (if b >> 23 & 255 == 0 { b & 0x8000_0000 } else { b }, w);
    let sum = |g: &Vec<(u32, u64)>| {
        let g: Vec<_> = g.iter().map(flush).collect();
        float_sum(&if half { halves_aligned(&g) } else { g })
    };
    let r = passes(&groups.iter().map(sum).collect::<Vec<_>>(), wbits);
    if r >> 23 & 255 == 0 { 0 } else { r }
}

/// gfx1036 filters halves (and 11 and 10-bit floats) as the f32 texels they make, each first cut (toward 0) to 21 bits below the
/// leading bit of the largest texel of weight above 0 (a texel of weight 0 does not count). Fits every
/// finite component of the R16F/RGBA16F blends (chip/blendfit8.py, 9,641, the specials'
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
    let one_pass = |t: &[(u32, u64)], wbits| passes(&[float_sum(t)], wbits);
    // chip (floatw2d.py): texel 1 + 2^-23 alone at weight 95/65536 gives 0x3abe0002 (exact rounding:
    // 0x3abe0001); 0x3f800001 at (256-a)(256-b) with 0xbf7fffff at a(256-b), b 74 a 59, gives
    // 0x3ec43802 (the floor at 35 bits decides). Planted: the exactly rounded sum must differ.
    let t = |x: f32| x.to_bits();
    let one_up = f32::from_bits(0x3f80_0001);
    assert_eq!(one_pass(&[(t(one_up), 95)], 16), 0x3abe_0002);
    assert_ne!((f64::from(one_up) * 95.0 / 65536.0) as f32, f32::from_bits(0x3abe_0002), "planted");
    let pair = [(0x3f80_0001, 197 * 182), (0xbf7f_ffff, 59 * 182)];
    assert_eq!(one_pass(&pair, 16), 0x3ec4_3802);
    assert_eq!(one_pass(&[(t(1.5), 65536)], 16), t(1.5));
    assert_eq!(one_pass(&[(t(-2.0), 32768), (t(2.0), 32768)], 16), 0);
    // halves (floatw2d.py HALF=1): 0x1742 at (256-a)(256-b) with 0xc42f at ab, a 1 b 1, gives
    // 0x3addd2e8: the small half keeps only its bits down to 21 below the large one's leading bit.
    // Planted: the halves unaligned must differ.
    let h = |x: u16| {
        let x = u32::from(x);
        (x & 0x8000) << 16 | ((x >> 10 & 31) + 112) << 23 | (x & 0x3ff) << 13
    };
    let pair = [(h(0x1742), 255 * 255), (h(0xc42f), 1)];
    assert_eq!(one_pass(&halves_aligned(&pair), 16), 0x3add_d2e8);
    assert_ne!(one_pass(&pair, 16), 0x3add_d2e8, "planted");
    // specials, flushes and zeros (blendspec.py, floatdenorm.py, floatw2d.py)
    let inf = f32::INFINITY.to_bits();
    assert_eq!(float_lanes(&[vec![(inf, 1), (t(1.0), 3)]], false, 16), inf);
    assert_eq!(float_lanes(&[vec![(inf, 1), (inf | 1 << 31, 3)]], false, 16), 0xffc0_0000);
    assert_eq!(float_lanes(&[vec![(0x7fc0_0000, 1), (t(1.0), 3)]], true, 16), 0xffc0_0000);
    assert_eq!(float_lanes(&[vec![(0x0012_3456, 65536)]], false, 16), 0);
    assert_eq!(float_lanes(&[vec![(0x8000_0000, 65536)]], false, 16), 0x8000_0000);
    assert_eq!(float_lanes(&[vec![(0x8000_0000, 1), (0x8000_0000, 65535)]], false, 16), 0);
    // a lone negative f32 denormal: -0 at full weight, +0 below it (floatw2d 0:80011111, 65,536 lanes)
    assert_eq!(float_lanes(&[vec![(0x8001_1111, 65536)]], false, 16), 0x8000_0000);
    assert_eq!(float_lanes(&[vec![(0x8001_1111, 65535), (0, 1)]], false, 16), 0);
    // 0x3f7565c0 at (256-a)(256-b) with the denormal 0x80011111 at ab, a 50 b 8: the chip 0x3f3f4c22
    let pair = [(0x3f75_65c0, 206 * 248), (0x8001_1111, 400)];
    assert_eq!(float_lanes(&[pair.to_vec()], false, 16), 0x3f3f_4c22);
    // a cube's corner texel from the three beside it (accu.py), where the running sum's carry decides the last
    // place. Planted: one exact sum must differ.
    let [on, u, v] = [0xc034_948e_u32, 0x3f9b_9e41, 0x3ffa_6f70];
    let three = [[(u, 21845)], [(v, 21845)], [(on, 21846)]];
    assert_eq!(passes(&three.map(|t| float_sum(&t)), 16), 0x3def_5644);
    assert_ne!(one_pass(&three.concat(), 16), 0x3def_5644, "planted");
    // 3-D (vol3d.py 0:3fabcdef 4:bfa9876b, a 1 b 0 c 128): the chip 0x3c110f60; one exact sum gives 0x3c110f5f
    let cross = [(0x3fab_cdef, 65280 * 128), (0xbfa9_876b, 65280 * 128)];
    assert_eq!(float_lanes(&[vec![cross[0]], vec![cross[1]]], false, 24), 0x3c11_0f60);
    assert_ne!(float_lanes(&[cross.to_vec()], false, 24), 0x3c11_0f60, "planted: one sum must differ");
    assert_ne!(one_pass(&pair, 16), one_pass(&pair[..1], 16), "planted: a kept denormal must differ here");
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

/// The layer of an array a sample's third coordinate names, a half to the even one and a NaN 0 (gfx1036,
/// pl2.py); 0 for any other image.
fn layer(image: &Image, z: f32) -> i64 {
    if image.kind != Shape::D2Array {
        return 0;
    }
    f64::from(z).round_ties_even().clamp(0.0, f64::from(image.size[2] - 1)) as i64
}

/// Texels with the weights a filter gives them, a list for each pass ([`passes`]).
type Passes = Vec<Vec<([u32; 4], u64)>>;

/// A sample of the levels `read`, each with its share in 256ths.
fn sample(m: &mut Machine, read: &[(Image, u64)], s: &Sampler, at: [f32; 3], by: [i64; 3], compare: Option<f32>) -> R<[u32; 4]> {
    let image = &read[0].0;
    // A compare sample: each texel's compare (1 or 0) is filtered as a sample of it would be, and the result
    // goes to every component the descriptor selects X to W for; a 0 or 1 select stays 0 or 1 (gfx1036:
    // cmpprobe.py select; GEQUAL tells the two apart). A format that does not compare ([`depth_compare`])
    // gives 0 to X..W even for ALWAYS, 0 for a 0 select and the WHOLE NUMBER 1 (not 1.0) for a 1 select:
    // cases-cmp cmp-point-f1-* (R8 unorm, every function) and cmp-rg32f-sel4567/sel5401 (RG32F).
    if compare.is_some() && depth_compare(0, image.format.kind, image.format.bits, 0.0, 0).is_none() {
        let seen = image.format.packed == Packed::Plain && matches!((image.format.kind, image.format.bits), (Kind::Unorm, [8, 0, 0, 0]) | (Kind::Float, [32, 32, 0, 0]));
        if !seen {
            m.open.insert("a compare sample of a format that does not compare, other than R8 unorm and RG32F");
        }
        return Ok(image.select.map(|k| u32::from(k == 1)));
    }
    if image.kind == Shape::Cube && compare.is_some() {
        return Err("a compare sample of a cube image".to_owned());
    }
    let finish = |bits: u32| image.select.map(|k| match k {
        0 => 0,
        1 => image.format.one(),
        _ => bits,
    });
    if let ([_], false) = (read, s.linear) {
        let p = point(image, s, at, by)?;
        return match compare {
            Some(v) => Ok(finish((image.compared(m, s, p, v)? as f32).to_bits())),
            None => image.picked(m, s, p),
        };
    }
    if image.whole() && compare.is_none() {
        return Err("a filtered sample of whole numbers".to_owned());
    }
    // (weights in 2^-16 of one or two axes, 2^-24 of three, and 256ths of the level; 2^-32 of a cube with its level)
    let (mut all, mut wbits) = (Vec::new(), 0);
    if s.linear && image.kind == Shape::Cube {
        // (the smaller level first, as below)
        for (level, share) in read.iter().rev() {
            all.extend(cube(m, level, s, at, *share)?);
        }
        return Ok(mix(m, image, all, 32));
    }
    for (level, share) in read {
        let (passes, bits) = if !s.linear {
            let p = point(level, s, at, by)?;
            (vec![vec![(value(m, level, s, p, compare)?, 1 << 16)]], 16)
        } else {
            linear(m, level, s, at, by, compare)?
        };
        all.extend(passes.into_iter().map(|p| p.into_iter().map(|(t, w)| (t, if read.len() > 1 { w * share } else { w })).collect()));
        wbits = if read.len() > 1 { bits + 8 } else { bits };
    }
    // (the smaller level's passes before the larger one's, and of a 3-D image's two slices the farther first:
    // of 24 orders alone in giving 4,096 lanes of R32F and 4,096 of R16F, viewcases.py corners)
    all.reverse();
    let got = mix(m, image, all, wbits);
    Ok(if compare.is_some() { finish(got[0]) } else { got })
}

/// A texel for a filter: its components, or its compare as 1.0 or 0.0.
fn value(m: &mut Machine, image: &Image, s: &Sampler, at: [i64; 3], compare: Option<f32>) -> R<[u32; 4]> {
    match compare {
        Some(v) => Ok([(image.compared(m, s, at, v)? as f32).to_bits(); 4]),
        None => image.sampled(m, s, at),
    }
}

/// The texel of a point sample.
fn point(image: &Image, s: &Sampler, at: [f32; 3], by: [i64; 3]) -> R<[i64; 3]> {
    if image.kind == Shape::Cube {
        let w = i64::from(image.size[0]);
        let [x, y] = face_place(at, w).map(|x| point_texel(x).clamp(0, w - 1));
        return Ok([x, y, cube_face(image, at[2])]);
    }
    let mut p = [0, 0, layer(image, at[2])];
    for k in 0..image.kind.axes() {
        let x = if card_place() { cut(at[k]) } else { tame(at[k], s.clamp[k]) } * f64::from(image.size[k]);
        // gfx1036 (chip/pointfit.py, 2,940 lanes at widths 7, 64 and 1000, exact edges, 1/512 and
        // 1/1024 either side, one float step either side): the place is snapped to the nearest 256th of a
        // texel first, then the texel is the one below. So a sample within half a 256th under an edge takes
        // the upper texel. Ties: up and to even give the same texel (an edge is a multiple of 256, even).
        // The guide does not say. Under the test-only 5080 switch: the floor of its cut place, as before.
        let i = if card_place() { x.floor() as i64 } else { point_texel(x) };
        p[k] = wrap(i + by[k], image.size[k], s.clamp[k])?;
    }
    Ok(p)
}

/// The texels of a linear filter on one, two or three axes, and the bits of their weights' whole.
fn linear(m: &mut Machine, image: &Image, s: &Sampler, at: [f32; 3], by: [i64; 3], compare: Option<f32>) -> R<(Passes, u32)> {
    let axes = image.kind.axes();
    let layer = layer(image, at[2]);
    let mut low = [(0i64, 0f64); 3];
    for (k, l) in low.iter_mut().enumerate().take(axes) {
        *l = footprint(image, s, at, k);
    }
    // (a pass for each slice of a 3-D image, one where the clamp makes both the same: same3d.py, 24,576 lanes)
    let slice = |up: i64| wrap(low[2].0 + up + by[2], image.size[2], s.clamp[2]);
    let apart = axes == 3 && slice(0)? != slice(1)?;
    let mut passes: Passes = vec![Vec::new(); if apart { 2 } else { 1 }];
    for corner in 0..1usize << axes {
        let mut p = [0, 0, layer];
        let mut weight = if axes == 1 { 256 } else { 1 };
        for k in 0..axes {
            let (up, a) = (corner >> k & 1, (low[k].1 * 256.0) as u64);
            weight *= if up == 1 { a } else { 256 - a };
            p[k] = wrap(low[k].0 + up as i64 + by[k], image.size[k], s.clamp[k])?;
        }
        if axes == 2 && card_place() {
            // (that card keeps the far corner's weight to 256ths, a half going up, and takes the
            // other three from it and the two places)
            let [a, b] = [low[0].1 * 256.0, low[1].1 * 256.0];
            let far = (a * b / 256.0 + 0.5).floor();
            weight = ([256.0 - a - b + far, a - far, b - far, far][corner] * 256.0) as u64;
        }
        if weight > 0 {
            passes[if apart { corner >> 2 } else { 0 }].push((value(m, image, s, p, compare)?, weight));
        }
    }
    Ok((passes, if axes == 3 { 24 } else { 16 }))
}

/// What a filter makes of its texels, each component by the chip's way for its field; weights in 2^-`wbits`.
fn mix(m: &mut Machine, image: &Image, passes: Passes, wbits: u32) -> [u32; 4] {
    let (bits, kind) = (image.format.bits, image.format.kind);
    if card_place() || !matches!(kind, Kind::Float | Kind::Unorm | Kind::Snorm) {
        m.open.insert("the last places of a filtered sample");
        return std::array::from_fn(|c| {
            let v: f64 = passes.iter().flatten().map(|(t, w)| *w as f64 / (1u64 << wbits) as f64 * f64::from(f32::from_bits(t[c]))).sum();
            ((v + v * super::num::nudge() * f64::from(f32::EPSILON)) as f32).to_bits()
        });
    }
    std::array::from_fn(|c| {
        let of: Vec<Vec<(u32, u64)>> = passes.iter().map(|p| p.iter().map(|&(t, w)| (t[c], w)).collect()).collect();
        // (the field the view's select gives this component; a constant is any field's 0 or 1)
        let field = image.format.stands_for((image.select[c].max(4) - 4) as usize);
        let curve = matches!(image.format.packed, Packed::Curve | Packed::Block(_, true));
        // Floats, and what a curve made of bytes: [`float_lanes`]. (16-bit floats and R11G11B10F alike:
        // chip/blendfit36.py, 3,072 of 3,072 components; nine bits and an exponent: viewcases.py formats)
        if kind == Kind::Float || curve && field < 3 {
            return float_lanes(&of, bits[field] != 32, wbits as i32);
        }
        // Normalised fields sum whole numbers ([`unorm_filter`]). A short one is first made as wide as another the
        // chip knows: four bits eight, two ten, one five. BC4's and BC5's are 64ths of a byte's.
        let (own, more) = match (bits[field], kind) {
            (14, Kind::Snorm) => (7, 6),
            (14, _) => (8, 6),
            (n, Kind::Snorm) => (n - 1, 0),
            (4, _) => (8, 0),
            (2, _) => (10, 0),
            (1, _) => (5, 0),
            (n, _) => (n, 0),
        };
        let full = f64::from(((1u32 << own) - 1) << more);
        let sums: Vec<i64> = of.iter().map(|p| p.iter().map(|&(t, w)| w as i64 * (f64::from(f32::from_bits(t)) * full).round() as i64).sum()).collect();
        // The alpha beside a curve is summed whole and then divided. Not all of it is known: of 16,320 lanes of
        // one texel each 619 are off, by 2^-30 at the most.
        if curve {
            m.open.insert("the last place of a filtered sRGB image's alpha");
            return copies(sums.iter().sum::<i64>() as u64, wbits, own);
        }
        if more > 0 {
            // (each of several passes to the nearest 2^-21, up from the middle, and the sum down to 2^-13)
            let s = if sums.len() > 1 { sums.iter().map(|&x| x + (1 << (wbits + more - 22)) >> (wbits + more - 21)).sum::<i64>() >> 8 << 3 } else { sums[0] >> (wbits + more - 13) << 3 };
            return unorm_filter(s.unsigned_abs(), own) | if s < 0 { 1 << 31 } else { 0 };
        }
        unorm_passes(&sums, wbits, own)
    })
}

/// The faces of a cube: the axis each looks along, and the axes of its place s and t (D3D's layout;
/// gfx1036, chip/cubefit.py).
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

/// The place on a cube's face of width `w`: the coordinates are held to the face, 1 to 2, a NaN to 1, whatever
/// the sampler's clamp (gfx1036, pl2.py, imgop3.py).
fn face_place(at: [f32; 3], w: i64) -> [f64; 2] {
    [at[0], at[1]].map(|c| if c.is_nan() { 0.0 } else { (f64::from(c).clamp(1.0, 2.0) - 1.0) * w as f64 })
}

/// The face's number is 8 times the cube's in an array and the face: the number cut toward zero, NaN and infinity 0; the cube
/// held to the array, the face to 5. Face -1 is face 5 and 100 face 4 (cubeprobe.py point).
fn cube_face(image: &Image, z: f32) -> i64 {
    cube_number(z).div_euclid(8).clamp(0, i64::from(image.size[2] / 6) - 1) * 6 + face(z) as i64
}

fn cube_number(z: f32) -> i64 {
    if !z.is_finite() { 0 } else { f64::from(z).trunc().clamp(-1e15, 1e15) as i64 }
}

fn face(z: f32) -> usize {
    cube_number(z).rem_euclid(8).min(5) as usize
}

/// The place `at` on the face `from` as one on the plane of the face `on`, the first laid flat beside the
/// other along their edge; the opposite face is without end away. So the steps of a level of detail are
/// taken where a quad's lanes lie on more than one face (gfx1036, lod68.py: 4,096 of 4,096).
fn unfold(on: usize, from: usize, at: [f32; 2]) -> [f32; 2] {
    if on == from {
        return at;
    }
    let ([n, s, t], [n1, s1, t1]) = (FACES[on], FACES[from]);
    let dot = |a: [f64; 3], b: [i64; 3]| (0..3).map(|k| a[k] * b[k] as f64).sum::<f64>();
    if dot(n.map(|x| x as f64), n1) != 0.0 {
        return [f32::INFINITY; 2];
    }
    let [a, b] = at.map(|c| 2.0 * f64::from(c) - 3.0);
    let d: [f64; 3] = std::array::from_fn(|k| n1[k] as f64 + a * s1[k] as f64 + b * t1[k] as f64);
    // (flat: along the next face's normal it goes on by what it goes back along this one's)
    let flat: [f64; 3] = std::array::from_fn(|k| if n[k] != 0 { 0.0 } else if n1[k] != 0 { n1[k] as f64 * (2.0 - dot(d, n)) } else { d[k] });
    [s, t].map(|x| (1.5 + dot(flat, x) / 2.0) as f32)
}

/// A sample of a cube image at the place the title gives it: `s / 2|ma| + 1.5`, `t / 2|ma| + 1.5` and the
/// face's number (gfx1036, chip/cubeprobe.py and cubefit.py; the guide does not say):
/// the place on the face is the coordinate less 1 (the face's number below). A point sample stays on its face, held to its edges. A filter takes a texel past an
/// edge from the next face (all 1,371 lanes off a corner fit), unless the sampler's bit 28 keeps it on
/// its face; at a corner, where three faces meet, the missing texel's weight is shared out (below).
fn cube(m: &mut Machine, image: &Image, s: &Sampler, at: [f32; 3], share: u64) -> R<Passes> {
    let w = i64::from(image.size[0]);
    let face = cube_face(image, at[2]);
    let x = face_place(at, w);
    let edge = |i: i64| i.clamp(0, w - 1);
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
    let (wa, wb) = ((a * 256.0) as u64, (b * 256.0) as u64);
    let weight = [(256 - wa) * (256 - wb), wa * (256 - wb), (256 - wa) * wb, wa * wb];
    Ok(four(texels, weight, share))
}

/// Four texels (row by row) under weights in 65536ths, times the level's share in 256ths, in passes under weights
/// in 2^-32. At a corner, where three faces meet, one is missing: a third of its weight goes to each of the others,
/// the share as whole 65536ths, what is left over one to the texel on the face, opposite the gap, and one to
/// the one after the gap in a gather's order (gfx1036, every corner of every face), each in a pass of its own, the two past the edges
/// first; the ordinary pass comes last (chip/f7.py, f9.py, f11.py: 22,702 R32F, 2,509 R16F, 3,028 R8 and 3,029
/// R16 lanes, none differs; the ordinary pass first misses 29).
fn four(texels: [Option<[u32; 4]>; 4], weight: [u64; 4], share: u64) -> Passes {
    let mut groups: Passes = Vec::new();
    if let Some(gone) = texels.iter().position(Option::is_none) {
        let third = |more: u64| (256 * share + more) / 3;
        let next = if matches!(gone, 1 | 2) { gone ^ 1 } else { gone ^ 2 };
        for o in [gone ^ 2, gone ^ 1, 3 - gone] {
            let third = third(if o == 3 - gone { 2 } else { u64::from(o == next) });
            groups.push(vec![(texels[o].unwrap_or_default(), weight[gone] * third)]);
        }
    }
    groups.push(texels.iter().zip(weight).filter_map(|(t, w)| t.map(|t| (t, w * share << 8))).collect());
    for g in &mut groups {
        g.retain(|&(_, w)| w > 0);
    }
    groups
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
/// (the next row), then against the clock. With a compare value each texel's answer, 1 or 0.
fn gather(m: &mut Machine, image: &Image, s: &Sampler, at: [f32; 3], by: [i64; 3], dmask: u8, compare: Option<f32>) -> R<[u32; 4]> {
    let cube = image.kind == Shape::Cube;
    if !(cube || matches!(image.kind, Shape::D2 | Shape::D2Array)) || !dmask.is_power_of_two() {
        return Err("a gather other than of one component of a 2D or cube image".to_owned());
    }
    let k = dmask.trailing_zeros() as usize;
    let (width, layer) = (i64::from(image.size[0]), if cube { cube_face(image, at[2]) } else { layer(image, at[2]) });
    let low: [i64; 2] = if cube {
        face_place(at, width).map(|x| filter_place(x).0)
    } else {
        [0, 1].map(|k| footprint(image, s, at, k).0 + by[k])
    };
    let mut texels = [None; 4];
    for (t, (dx, dy)) in texels.iter_mut().zip([(0, 0), (1, 0), (0, 1), (1, 1)]) {
        let p = if cube && s.no_cube_wrap {
            [(low[0] + dx).clamp(0, width - 1), (low[1] + dy).clamp(0, width - 1), layer]
        } else if cube {
            match cube_neighbour(layer, low[0] + dx, low[1] + dy, width) {
                Some(p) => p,
                None => continue,
            }
        } else {
            [wrap(low[0] + dx, image.size[0], s.clamp[0])?, wrap(low[1] + dy, image.size[1], s.clamp[1])?, layer]
        };
        *t = Some(match compare {
            Some(v) => [(image.compared(m, s, p, v)? as f32).to_bits(); 4],
            None => image.sampled(m, s, p)?,
        });
    }
    // at a cube's corner the texel that is none is what a filter makes of the other three (chip: cg.py, cg2.py)
    if let Some(gone) = texels.iter().position(Option::is_none) {
        let mut weight = [0; 4];
        weight[gone] = 1 << 16;
        texels[gone] = Some(mix(m, image, four(texels, weight, 256), 32));
    }
    Ok([2, 3, 1, 0].map(|t| texels[t].map_or(0, |t| t[k])))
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
/// Only two formats compare (gfx1036, chip/cmpprobe.py; the guide does not say):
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
