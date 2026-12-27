//! Formatted buffer reads and writes: one element of a format to and from four components.
//!
//! The formats' numbers are the guide's table 47. A packed format's name lists its fields from
//! the top of the dword down (`2_10_10_10`: W on top, X in the low ten bits).

use super::block::Block;
use super::num::{F16, F32, Fmt, int, round, value};
use super::run::R;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

use Kind::{Float, Sint, Snorm, Sscaled, Uint, Unorm, Uscaled};

/// A format: the bits of X, Y, Z and W (0: not in it), the first in the lowest bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Format {
    pub bits: [u32; 4],
    pub kind: Kind,
    pub packed: Packed,
}

/// What is more to a format than its fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Packed {
    Plain,
    /// The first three components are sRGB.
    Curve,
    /// Three fractions of nine bits with one exponent.
    Shared,
    /// 4 x 4 texels in a block, and whether red, green and blue are sRGB.
    Block(Block, bool),
}

impl Format {
    pub fn of(n: u32) -> R<Format> {
        const ALL: [Kind; 7] = [Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float];
        const WHOLE: [Kind; 3] = [Uint, Sint, Float];
        let (bits, kind) = match n {
            1..=6 => ([8, 0, 0, 0], ALL[n as usize - 1]),
            7..=13 => ([16, 0, 0, 0], ALL[n as usize - 7]),
            14..=19 => ([8, 8, 0, 0], ALL[n as usize - 14]),
            20..=22 => ([32, 0, 0, 0], WHOLE[n as usize - 20]),
            23..=29 => ([16, 16, 0, 0], ALL[n as usize - 23]),
            30..=36 => ([11, 11, 10, 0], ALL[n as usize - 30]),
            37..=43 => ([10, 11, 11, 0], ALL[n as usize - 37]),
            44..=49 => ([2, 10, 10, 10], ALL[n as usize - 44]),
            50..=55 => ([10, 10, 10, 2], ALL[n as usize - 50]),
            56..=61 => ([8; 4], ALL[n as usize - 56]),
            62..=64 => ([32, 32, 0, 0], WHOLE[n as usize - 62]),
            65..=71 => ([16; 4], ALL[n as usize - 65]),
            72..=74 => ([32, 32, 32, 0], WHOLE[n as usize - 72]),
            75..=77 => ([32; 4], WHOLE[n as usize - 75]),
            _ => return Err(format!("buffer format {n}")),
        };
        Ok(Format { bits, kind, packed: Packed::Plain })
    }
    /// The format of an image: a buffer's, or one only images have (numbers 128 to 182: `GFX10_FORMAT` of
    /// Mesa's `gfx10-rsrc.json`).
    pub fn image(n: u32) -> R<Format> {
        use Packed::{Curve, Plain, Shared};
        let block = |b: Block, bits: [u32; 4], kind: Kind, curve: bool| (bits, kind, Packed::Block(b, curve));
        let (bits, kind, packed) = match n {
            128 => ([8, 0, 0, 0], Unorm, Curve),
            129 => ([8, 8, 0, 0], Unorm, Curve),
            130 => ([8; 4], Unorm, Curve),
            132 => ([9, 9, 9, 0], Float, Shared),
            133 => ([5, 6, 5, 0], Unorm, Plain),
            134 => ([5, 5, 5, 1], Unorm, Plain),
            135 => ([1, 5, 5, 5], Unorm, Plain),
            136 => ([4; 4], Unorm, Plain),
            169 | 170 => block(Block::One, [8; 4], Unorm, n == 170),
            171 | 172 => block(Block::Two, [8; 4], Unorm, n == 172),
            173 | 174 => block(Block::Three, [8; 4], Unorm, n == 174),
            175 | 176 => block(Block::Four { signed: n == 176 }, [14, 0, 0, 0], if n == 176 { Snorm } else { Unorm }, false),
            177 | 178 => block(Block::Five { signed: n == 178 }, [14, 14, 0, 0], if n == 178 { Snorm } else { Unorm }, false),
            179 | 180 => block(Block::Six { signed: n == 180 }, [16, 16, 16, 0], Float, false),
            181 | 182 => block(Block::Seven, [8; 4], Unorm, n == 182),
            78.. => return Err(format!("image format {n}")),
            _ => return Format::of(n),
        };
        Ok(Format { bits, kind, packed })
    }
    /// The texels on a side of an element.
    pub fn side(self) -> u32 {
        if matches!(self.packed, Packed::Block(..)) { 4 } else { 1 }
    }
    /// The element's bytes.
    pub fn size(self) -> usize {
        match self.packed {
            Packed::Shared => return 4,
            Packed::Block(b, _) => return b.bytes(),
            _ => {}
        }
        self.bits.iter().sum::<u32>() as usize / 8
    }
    fn whole(self) -> bool {
        matches!(self.kind, Uint | Sint)
    }
    /// The 1 of this format's components.
    pub fn one(self) -> u32 {
        if self.whole() { 1 } else { 0x3f80_0000 }
    }
    /// The component a select of component `k` gives: those the format has, over and over (one alone in
    /// all four, X and Y again for Z and W, X for the W of three). Every format of the chip does so; the
    /// guide is silent (U_Lim for the console).
    pub fn stands_for(self, k: usize) -> usize {
        k % self.bits.iter().filter(|&&b| b != 0).count()
    }
    /// [`Format::read`] of texel `k` (row by row) of a block.
    pub fn read_at(self, bytes: &[u8], k: usize) -> [Option<u32>; 4] {
        match self.packed {
            Packed::Block(b, curve) => b.read(bytes, k, curve),
            _ => self.read(bytes),
        }
    }
    /// The components of the element `bytes` as 32-bit results; `None` for one it has not.
    pub fn read(self, bytes: &[u8]) -> [Option<u32>; 4] {
        if self.packed == Packed::Shared {
            // (exact in an f32: the exponent counts from 2^-24, there is no leading 1)
            let all = u32::from_le_bytes(std::array::from_fn(|k| bytes[k]));
            let step = 2f32.powi((all >> 27) as i32 - 24);
            return [0, 9, 18, 32].map(|s| (s < 32).then(|| ((all >> s & 511) as f32 * step).to_bits()));
        }
        let mut all = [0; 16];
        all[..bytes.len()].copy_from_slice(bytes);
        let all = u128::from_le_bytes(all);
        let mut at = 0;
        self.bits.map(|n| {
            let field = (all >> at & ((1u128 << n) - 1)) as u32;
            at += n;
            (n != 0).then(|| if self.packed == Packed::Curve && at <= 24 { srgb(field) } else { one(field, n, self.kind) })
        })
    }
    /// Which of a store's registers (0 to 3; `Err` of a constant select) each field takes, by the view's
    /// selects, and whether that was measured. The guide is silent; the chip (13 selects on formats of
    /// one to four components) does not turn the selects around one by one: it tells a few orders apart.
    pub fn sources(self, sel: [u32; 4]) -> ([Result<usize, u32>; 4], bool) {
        let of = |s: u32| if s < 4 { Err(s) } else { Ok(s as usize - 4) };
        match self.bits.iter().filter(|&&b| b != 0).count() {
            1 => ([Ok(if sel[0] == 4 { 0 } else { 3 }); 4], true),
            2 => {
                let (x, y) = match sel {
                    [4, 5, 0, 1] => (0, 1),
                    [5, 4, 0, 1] => (1, 0),
                    [4, ..] | [0, _, _, 4] => (0, 3),
                    _ => (3, 0),
                };
                ([Ok(x), Ok(y), Ok(0), Ok(0)], true)
            }
            3 => (sel.map(of), true),
            // (the second select tells whether the order is turned about)
            _ if sel[1] == 5 || sel[1] == 6 => (sel.map(of), true),
            _ => ([3, 2, 1, 0].map(|k| of(sel[k]).map(|r| 3 - r)), sel[1] != 7),
        }
    }
    /// A component read into 16 bits. The chip: whole numbers are held at the half's ends, a float format's are
    /// cut toward zero, the others go to the nearest, a scaled 65535 held at the largest half.
    pub fn narrow(self, x: u32) -> u32 {
        match self.kind {
            Uint => x.min(0xffff),
            Sint => (x as i32).clamp(i16::MIN.into(), i16::MAX.into()) as u32 & 0xffff,
            Float => cut(x, F16),
            _ => match round(value(x.into(), F32, false), F16, 0, false) as u32 {
                h if h & 0x7fff == 0x7c00 => h - 1,
                h => h,
            },
        }
    }
    /// A 16-bit component of a store as the 32-bit one [`Format::write`] takes.
    pub fn widen(self, half: u32) -> u32 {
        match self.kind {
            Uint => half,
            Sint => half as u16 as i16 as u32,
            _ => round(value(half.into(), F16, false), F32, 0, false) as u32,
        }
    }
    /// The element's bytes with these components (the missing ones of the format are not read). How each is
    /// rounded is the chip's answer (the guide is silent): normalised ones to the nearest, the middle
    /// of two away from zero; scaled ones as if they were normalised; whole ones held at the field's ends;
    /// floats cut toward zero.
    pub fn write(self, c: [u32; 4]) -> Vec<u8> {
        let (mut all, mut at) = (0u128, 0);
        for (c, n) in c.into_iter().zip(self.bits) {
            if n != 0 {
                all |= u128::from(stored(c, n, self.kind)) << at;
                at += n;
            }
        }
        all.to_le_bytes()[..self.size()].to_vec()
    }
}

/// An sRGB byte made linear: the curve's value to eight bits from its leading one (gfx1036, all 256; the
/// same for a load, a sample and a block's colour).
pub fn srgb(byte: u32) -> u32 {
    let v = f64::from(byte) / 255.0;
    let v = if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
    let bits = (v as f32).to_bits();
    bits + 0x8000 & !0xffff
}

/// The single `c` in the smaller float format `f`, cut toward zero; a NaN keeps the top bits of its
/// payload, quiet or not, and stays one.
pub fn cut(c: u32, f: Fmt) -> u32 {
    let x = value(c.into(), F32, false);
    if F32.is_nan(c.into()) {
        let payload = (c & 0x7f_ffff) >> (24 - f.p);
        return (c >> 31) * f.sign() as u32 | f.inf() as u32 | payload.max(1);
    }
    round(x, f, 3, false) as u32
}

/// The 32-bit component `c` as a field of `n` bits.
fn stored(c: u32, n: u32, kind: Kind) -> u32 {
    let low = ((1u64 << n) - 1) as u32;
    let signed = match kind {
        Uint => return c.min(low),
        Sint => {
            let top = (low >> 1) as i32;
            return (c as i32).clamp(-top - 1, top) as u32 & low;
        }
        Float if n == 32 => return c,
        Float if n == 16 => return cut(c, F16),
        // Eleven and ten bits: a half's five bits of exponent, no sign: below zero is zero.
        Float if c >> 31 == 1 && !F32.is_nan(c.into()) => return 0,
        Float => return cut(c, Fmt { p: n - 4, ..F16 }) & low,
        Unorm | Uscaled => false,
        Snorm | Sscaled => true,
    };
    let x = f64::from(f32::from_bits(c));
    if x.is_nan() {
        return 0;
    }
    let top = if signed { low >> 1 } else { low };
    // (a float by at most 2^16 - 1: exact in a double; its `round` takes the middle away from zero)
    let x = (x.clamp(if signed { -1.0 } else { 0.0 }, 1.0) * f64::from(top)).round();
    (if signed { x as i32 as u32 } else { x as u32 }) & low
}

fn one(field: u32, n: u32, kind: Kind) -> u32 {
    let signed = ((field << (32 - n)) as i32) >> (32 - n);
    let x: f32 = match kind {
        Uint => return field,
        Sint => return signed as u32,
        Uscaled => return round(int(field.into()), F32, 0, false) as u32,
        Sscaled => return round(int(signed.into()), F32, 0, false) as u32,
        // (the nearest float: a quotient by at most 2^16 - 1 is never so near the middle of
        // two that the division in doubles could cross it)
        Unorm => (f64::from(field) / f64::from((1u32 << n) - 1)) as f32,
        Snorm => (f64::from(signed) / f64::from((1u32 << (n - 1)) - 1)).max(-1.0) as f32,
        Float => {
            let f = match n {
                32 => return field,
                16 => F16,
                // Five bits of exponent as a half's, no sign, and the rest of the fraction.
                _ => Fmt { p: n - 4, ..F16 },
            };
            return round(value(field.into(), f, false), F32, 0, false) as u32;
        }
    };
    x.to_bits()
}

#[test]
fn elements_of_every_kind_read_as_their_values() {
    let read = |n: u32, bytes: &[u8]| Format::of(n).unwrap().read(bytes);
    let f = |x: f32| Some(x.to_bits());
    assert_eq!(read(56, &[0, 255, 51, 128]), [f(0.0), f(1.0), f(0.2), f(128.0 / 255.0)]);
    assert_eq!(read(57, &[0x80, 0x81, 0x7f, 0]), [f(-1.0), f(-1.0), f(1.0), f(0.0)]);
    assert_eq!(read(60, &[1, 2, 3, 255]), [Some(1), Some(2), Some(3), Some(255)]);
    assert_eq!(read(61, &[255, 0, 1, 128]), [Some(u32::MAX), Some(0), Some(1), Some(-128i32 as u32)]);
    assert_eq!(read(29, &[0, 0x3c, 1, 0]), [f(1.0), f(2f32.powi(-24)), None, None]);
    // R10G10B10A2: X in the low bits. R11G11B10: 1.0 in X is exponent 15.
    assert_eq!(read(50, &(3u32 << 30 | 1023).to_le_bytes()), [f(1.0), f(0.0), f(0.0), f(1.0)]);
    assert_eq!(read(36, &(15u32 << 6 | 1 << 11 | 31 << 27).to_le_bytes()), [f(1.0), f(2f32.powi(-20)), f(f32::INFINITY), None]);
    assert_eq!(read(3, &[200]), [f(200.0), None, None, None]);
    // A NaN keeps its sign and payload, and a signalling one stays one (gfx1036: buffers and images).
    for (half, single) in [(0xfc01u16, 0xff80_2000), (0xfe56, 0xffca_c000), (0x7e12, 0x7fc2_4000), (0x7c0a, 0x7f81_4000)] {
        assert_eq!(read(13, &half.to_le_bytes())[0], Some(single));
    }
    assert_eq!(read(36, &0x7c1u32.to_le_bytes())[0], Some(0x7f82_0000));
    assert!(Format::of(0).is_err() && Format::of(78).is_err());
}

#[test]
fn what_is_written_reads_back() {
    for (n, c) in [(77, [1, 2, 3, 4]), (75, [5, 6, 7, 8]), (60, [1, 2, 3, 255]), (71, [0x3f80_0000, 0xc000_0000, 0, 0x3f00_0000])] {
        let f = Format::of(n).unwrap();
        assert_eq!(f.read(&f.write(c)), c.map(Some), "format {n}");
    }
}

#[test]
fn normalised_and_packed_fields_are_written_as_the_chip_does() {
    let write = |n: u32, c: [f32; 4]| Format::of(n).unwrap().write(c.map(f32::to_bits));
    assert_eq!(write(56, [0.0, 1.0, 0.2, 2.0]), [0, 255, 51, 255]);
    assert_eq!(write(57, [-1.0, -2.0, 1.0, 0.0]), [0x81, 0x81, 0x7f, 0]);
    assert_eq!(write(50, [1.0, 0.0, 0.0, 1.0]), (3u32 << 30 | 1023).to_le_bytes());
    // a scaled one as a normalised one
    assert_eq!((write(3, [1.0; 4]), write(4, [-9.0; 4])), (vec![255], vec![0x81]));
    // R11G11B10: 1.0 is exponent 15; below zero is zero; what lies between two is cut
    assert_eq!(write(36, [1.01, -4.0, f32::INFINITY, 0.0]), (15u32 << 6 | 31 << 27).to_le_bytes());
    assert_eq!(write(1, [127.3 / 255.0; 4]), [127]);
    let f = Format::of(5).unwrap();
    assert_eq!((f.write([300; 4]), Format::of(6).unwrap().write([-300i32 as u32; 4])), (vec![255], vec![0x80]));
    // every normalised field written from what it reads as is itself (scaled ones are not)
    for n in [1, 2, 7, 8, 50, 51, 56, 57, 65, 66] {
        let f = Format::of(n).unwrap();
        for k in 0..256u32 {
            let bytes: Vec<u8> = (0..f.size() as u32).map(|i| (k.wrapping_mul(37).wrapping_add(i * 91) ^ k) as u8).collect();
            let back = f.write(f.read(&bytes).map(|x| x.unwrap_or(0)));
            // (the least signed value reads as -1, the next one's)
            assert_eq!(f.read(&back), f.read(&bytes), "format {n}, {bytes:02x?}");
        }
    }
}
