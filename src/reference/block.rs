//! Block-compressed formats: 4 x 4 texels in 8 or 16 bytes, decoded as gfx1036 does (chip/viewcases.py).
//!
//! What the formats' documents leave to the maker (Direct3D 11.3 functional specification, 19.5) is the
//! rounding between two ends: this chip has weights in 64ths everywhere, 21 and 43 for a third, a half going
//! up. BC4 and BC5 keep the 64ths, so they have 14 bits; BC3's alpha is rounded to 8.
//!
//! The tables of the formats (the shapes of two and three parts, their short texels, BC6H's bit layouts) were taken from
//! bcdec by Sergii "iOrange" Kudlai (https://github.com/iOrange/bcdec), which is in the public domain by its second license
//! (the Unlicense), and written in the form below by a script. The arithmetic is the chip's.

use super::formats::srgb;
use super::image::unorm_filter;

/// Weights in 64ths for an index of two, three or four bits.
const THIRDS: [i32; 4] = [0, 21, 43, 64];
const SEVENTHS: [i32; 8] = [0, 9, 18, 27, 37, 46, 55, 64];
const FIFTHS: [i32; 6] = [0, 13, 26, 38, 51, 64];
const FIFTEENTHS: [i32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

/// A format of blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Block {
    One,
    Two,
    Three,
    Four { signed: bool },
    Five { signed: bool },
    Six { signed: bool },
    Seven,
}

impl Block {
    pub fn bytes(self) -> usize {
        if matches!(self, Block::One | Block::Four { .. }) { 8 } else { 16 }
    }

    /// Texel `k` (row by row) of a block as 32-bit results, `None` for a component the format has not;
    /// `curve`: red, green and blue are sRGB.
    pub fn read(self, b: &[u8], k: usize, curve: bool) -> [Option<u32>; 4] {
        let unorm = |x: u32| (x as f32 / 255.0).to_bits();
        let color = |c: [u32; 4]| [0, 1, 2, 3].map(|i| Some(if curve && i < 3 { srgb(c[i]) } else { unorm(c[i]) }));
        match self {
            Block::One => color(ends(b, k, true)),
            Block::Two => {
                let [r, g, bl, _] = ends(&b[8..], k, false);
                color([r, g, bl, u32::from(b[k / 2] >> (4 * (k % 2)) & 15) * 17])
            }
            Block::Three => {
                let [r, g, bl, _] = ends(&b[8..], k, false);
                color([r, g, bl, (ramp(b, k, false) + 32 >> 6) as u32])
            }
            Block::Four { signed } => [Some(fine(ramp(b, k, signed), signed)), None, None, None],
            Block::Five { signed } => [Some(fine(ramp(b, k, signed), signed)), Some(fine(ramp(&b[8..], k, signed), signed)), None, None],
            Block::Six { signed } => {
                let [r, g, bl] = half(b, k, signed);
                [Some(r), Some(g), Some(bl), None]
            }
            Block::Seven => color(seven(b, k)),
        }
    }
}

/// BC4's number of 255 x 64 or 127 x 64.
fn fine(x: i32, signed: bool) -> u32 {
    if signed {
        return ((f64::from(x) / (127.0 * 64.0)) as f32).to_bits();
    }
    // (the chip's division by 255, as its filter's: the last place differs from the nearest at some)
    unorm_filter(x as u64 * 1024, 8)
}

fn between(a: i32, b: i32, w: i32) -> i32 {
    a * (64 - w) + b * w
}

/// BC1's colours, and BC2's and BC3's without `three` (where the first end is not above the second: a
/// middle, and nothing).
fn ends(b: &[u8], k: usize, three: bool) -> [u32; 4] {
    let end = |i: usize| u32::from(b[i]) | u32::from(b[i + 1]) << 8;
    let (c, d) = (end(0), end(2));
    let wide = |c: u32| [c >> 11 << 3 | c >> 13, (c >> 5 & 63) << 2 | (c >> 9 & 3), (c & 31) << 3 | (c >> 2 & 7)].map(|x| x as i32);
    let (p, q) = (wide(c), wide(d));
    let i = b[4 + k / 4] >> (2 * (k % 4)) & 3;
    let w = match i {
        0 => 0,
        1 => 64,
        2 if three && c <= d => 32,
        3 if three && c <= d => return [0; 4],
        2 => THIRDS[1],
        _ => THIRDS[2],
    };
    let [r, g, bl] = [0, 1, 2].map(|k| (between(p[k], q[k], w) + 32 >> 6) as u32);
    [r, g, bl, 255]
}

/// BC4's ramp between two ends, times 64.
fn ramp(b: &[u8], k: usize, signed: bool) -> i32 {
    let end = |x: u8| if signed { i32::from(x as i8) } else { i32::from(x) };
    let (p, q) = (end(b[0]), end(b[1]));
    let bits = b[2..8].iter().rev().fold(0u64, |a, &x| a << 8 | u64::from(x));
    let i = (bits >> (3 * k) & 7) as usize;
    let eight = p > q;
    // (-128 is -127, but as itself in the question which end is above)
    let (p, q) = if signed { (p.max(-127), q.max(-127)) } else { (p, q) };
    match i {
        0 => p * 64,
        1 => q * 64,
        _ if eight => between(p, q, SEVENTHS[i - 1]),
        6 => if signed { -127 * 64 } else { 0 },
        7 => if signed { 127 * 64 } else { 255 * 64 },
        _ => between(p, q, FIFTHS[i - 1]),
    }
}

/// The bits of a block from the lowest on.
struct Bits(u128);

impl Bits {
    fn take(&mut self, n: u32) -> u32 {
        let x = (self.0 & ((1 << n) - 1)) as u32;
        self.0 >>= n;
        x
    }
}

/// Texel `k`'s index among 16 of `n` bits, where the texels in `short` have one less.
fn index(bits: &mut Bits, n: u32, k: usize, short: &[usize]) -> usize {
    (0..16).map(|t| (t, bits.take(n - u32::from(short.contains(&t))) as usize)).filter(|x| x.0 == k).map(|x| x.1).sum()
}

fn seven(b: &[u8], k: usize) -> [u32; 4] {
    let mode = b[0].trailing_zeros() as usize;
    if mode > 7 {
        return [0; 4];
    }
    // parts, bits of the shape, of a colour, of alpha, an extra bit for each end (1) or each part (2), index bits
    let (parts, shape, color, alpha, extra, n) =
        [(3, 4, 4, 0, 1, 3), (2, 6, 6, 0, 2, 3), (3, 6, 5, 0, 0, 2), (2, 6, 7, 0, 1, 2), (1, 0, 5, 6, 0, 2), (1, 0, 7, 8, 0, 2), (1, 0, 7, 7, 1, 4), (2, 6, 5, 5, 1, 2)][mode];
    let mut bits = Bits(u128::from_le_bytes(std::array::from_fn(|i| b[i])));
    bits.take(mode as u32 + 1);
    let shape = bits.take(shape) as usize;
    let turn = if mode == 4 || mode == 5 { bits.take(2) as usize } else { 0 };
    let other = mode == 4 && bits.take(1) == 1;
    let mut e = [[255; 4]; 6];
    for c in 0..4 {
        for end in e.iter_mut().take(2 * parts).filter(|_| c < 3 || alpha > 0) {
            end[c] = bits.take(if c < 3 { color } else { alpha });
        }
    }
    let mut low = [0; 6];
    for p in 0..2 * parts {
        low[p] = match extra {
            1 => bits.take(1),
            2 if p % 2 == 0 => bits.take(1),
            2 => low[p - 1],
            _ => 0,
        };
    }
    for (end, low) in e.iter_mut().zip(low) {
        for (c, x) in end.iter_mut().enumerate().filter(|(c, _)| *c < 3 || alpha > 0) {
            let n = if c < 3 { color } else { alpha } + u32::from(extra > 0);
            let v = if extra > 0 { *x << 1 | low } else { *x } << (8 - n);
            *x = v | v >> n;
        }
    }
    let (part, short) = match parts {
        1 => (0, vec![0]),
        2 => (usize::from(TWO[shape].0 >> k & 1), vec![0, TWO[shape].1.into()]),
        _ => ((THREE[shape].0 >> (2 * k) & 3) as usize, vec![0, THREE[shape].1.into(), THREE[shape].2.into()]),
    };
    let weight = |n: u32, i: usize| match n {
        2 => THIRDS[i],
        3 => SEVENTHS[i],
        _ => FIFTEENTHS[i],
    };
    let mut w = weight(n, index(&mut bits, n, k, &short));
    let mut wa = w;
    if mode == 4 || mode == 5 {
        let n = if mode == 4 { 3 } else { 2 };
        wa = weight(n, index(&mut bits, n, k, &[0]));
        if other {
            (w, wa) = (wa, w);
        }
    }
    let mut c: [u32; 4] = std::array::from_fn(|c| (between(e[2 * part][c] as i32, e[2 * part + 1][c] as i32, if c < 3 { w } else { wa }) + 32 >> 6) as u32);
    if turn > 0 {
        c.swap(3, turn - 1);
    }
    c
}

/// BC6H's texel as three 32-bit floats.
fn half(b: &[u8], k: usize, signed: bool) -> [u32; 3] {
    let all = u128::from_le_bytes(std::array::from_fn(|i| b[i]));
    let Some((at, &(_, n, steps, places))) = HALF.iter().enumerate().find(|(_, m)| m.0 == all as u32 & if m.0 < 2 { 3 } else { 31 }) else {
        return [0; 3];
    };
    let mut bits = Bits(all);
    bits.take(if at < 2 { 2 } else { 5 });
    let (mut e, mut shape) = ([[0i32; 4]; 3], 0);
    for p in places.split(' ') {
        let (what, range) = p.split_at(if p.starts_with('d') { 1 } else { 2 });
        let (hi, lo) = range.split_once(':').unwrap_or((range, range));
        let (hi, lo): (u32, u32) = (hi.parse().unwrap_or(0), lo.parse().unwrap_or(0));
        let count = hi.abs_diff(lo) + 1;
        let x = bits.take(count);
        // (an end written from its low bit to its high one lies the other way round)
        let x = if hi < lo { x.reverse_bits() >> (32 - count) } else { x } << hi.min(lo);
        match what.as_bytes() {
            [c, w] => e[match c { b'r' => 0, b'g' => 1, _ => 2 }][usize::from((w - b'w') & 3)] |= x as i32,
            _ => shape = x as usize,
        }
    }
    let sign = |x: i32, n: u32| x << (32 - n) >> (32 - n);
    let one = at >= 10;
    for (c, e) in e.iter_mut().enumerate() {
        if signed {
            e[0] = sign(e[0], n);
        }
        for i in 1..if one { 2 } else { 4 } {
            // (the ninth mode and the tenth give their ends whole, the others as steps from the first)
            if at == 9 || at == 10 {
                e[i] = if signed { sign(e[i], n) } else { e[i] };
            } else {
                let x = sign(e[i], steps[c]) + e[0] & ((1i64 << n) - 1) as i32;
                e[i] = if signed { sign(x, n) } else { x };
            }
        }
        for x in e.iter_mut() {
            *x = whole(*x, n, signed);
        }
    }
    let (part, w) = if one {
        (0, FIFTEENTHS[index(&mut bits, 4, k, &[0])])
    } else {
        (usize::from(TWO[shape].0 >> k & 1), SEVENTHS[index(&mut bits, 3, k, &[0, TWO[shape].1.into()])])
    };
    e.map(|e| {
        let x = between(e[2 * part], e[2 * part + 1], w) + 32 >> 6;
        let h = if signed { (x.abs() * 31 >> 5) as u32 | if x < 0 { 0x8000 } else { 0 } } else { (x * 31 >> 6) as u32 };
        super::num::round(super::num::value(h.into(), super::num::F16, false), super::num::F32, 0, false) as u32
    })
}

/// An end of `n` bits as one of 16.
fn whole(x: i32, n: u32, signed: bool) -> i32 {
    if !signed {
        return match x {
            _ if n >= 15 => x,
            0 => 0,
            x if x == (1 << n) - 1 => 0xffff,
            x => (x << 16) + 0x8000 >> n,
        };
    }
    let y = match x.abs() {
        _ if n >= 16 => return x,
        0 => 0,
        y if y >= (1 << (n - 1)) - 1 => 0x7fff,
        y => (y << 15) + 0x4000 >> (n - 1),
    };
    if x < 0 { -y } else { y }
}

/// BC6H's modes: the bits that name one, an endpoint's bits, the bits of the red, green and blue steps, and where each bit lies, in
/// order: `rw9:0` is bits 0 to 9 of red's first endpoint, one written the other way round is stored so; w x y z the endpoints, d the shape.
const HALF: [(u32, u32, [u32; 3], &str); 14] = [
    (0, 10, [5, 5, 5], "gy4 by4 bz4 rw9:0 gw9:0 bw9:0 rx4:0 gz4 gy3:0 gx4:0 bz0 gz3:0 bx4:0 bz1 by3:0 ry4:0 bz2 rz4:0 bz3 d4:0"),
    (1, 7, [6, 6, 6], "gy5 gz4 gz5 rw6:0 bz0 bz1 by4 gw6:0 by5 bz2 gy4 bw6:0 bz3 bz5 bz4 rx5:0 gy3:0 gx5:0 gz3:0 bx5:0 by3:0 ry5:0 rz5:0 d4:0"),
    (2, 11, [5, 4, 4], "rw9:0 gw9:0 bw9:0 rx4:0 rw10 gy3:0 gx3:0 gw10 bz0 gz3:0 bx3:0 bw10 bz1 by3:0 ry4:0 bz2 rz4:0 bz3 d4:0"),
    (6, 11, [4, 5, 4], "rw9:0 gw9:0 bw9:0 rx3:0 rw10 gz4 gy3:0 gx4:0 gw10 gz3:0 bx3:0 bw10 bz1 by3:0 ry3:0 bz0 bz2 rz3:0 gy4 bz3 d4:0"),
    (10, 11, [4, 4, 5], "rw9:0 gw9:0 bw9:0 rx3:0 rw10 by4 gy3:0 gx3:0 gw10 bz0 gz3:0 bx4:0 bw10 by3:0 ry3:0 bz1 bz2 rz3:0 bz4 bz3 d4:0"),
    (14, 9, [5, 5, 5], "rw8:0 by4 gw8:0 gy4 bw8:0 bz4 rx4:0 gz4 gy3:0 gx4:0 bz0 gz3:0 bx4:0 bz1 by3:0 ry4:0 bz2 rz4:0 bz3 d4:0"),
    (18, 8, [6, 5, 5], "rw7:0 gz4 by4 gw7:0 bz2 gy4 bw7:0 bz3 bz4 rx5:0 gy3:0 gx4:0 bz0 gz3:0 bx4:0 bz1 by3:0 ry5:0 rz5:0 d4:0"),
    (22, 8, [5, 6, 5], "rw7:0 bz0 by4 gw7:0 gy5 gy4 bw7:0 gz5 bz4 rx4:0 gz4 gy3:0 gx5:0 gz3:0 bx4:0 bz1 by3:0 ry4:0 bz2 rz4:0 bz3 d4:0"),
    (26, 8, [5, 5, 6], "rw7:0 bz1 by4 gw7:0 by5 gy4 bw7:0 bz5 bz4 rx4:0 gz4 gy3:0 gx4:0 bz0 gz3:0 bx5:0 by3:0 ry4:0 bz2 rz4:0 bz3 d4:0"),
    (30, 6, [6, 6, 6], "rw5:0 gz4 bz0 bz1 by4 gw5:0 gy5 by5 bz2 gy4 bw5:0 gz5 bz3 bz5 bz4 rx5:0 gy3:0 gx5:0 gz3:0 bx5:0 by3:0 ry5:0 rz5:0 d4:0"),
    (3, 10, [10, 10, 10], "rw9:0 gw9:0 bw9:0 rx9:0 gx9:0 bx9:0"),
    (7, 11, [9, 9, 9], "rw9:0 gw9:0 bw9:0 rx8:0 rw10 gx8:0 gw10 bx8:0 bw10"),
    (11, 12, [8, 8, 8], "rw9:0 gw9:0 bw9:0 rx7:0 rw10:11 gx7:0 gw10:11 bx7:0 bw10:11"),
    (15, 16, [4, 4, 4], "rw9:0 gw9:0 bw9:0 rx3:0 rw10:15 gx3:0 gw10:15 bx3:0 bw10:15"),
];

/// The shapes of two parts: bit k is texel k's part (row by row); and the texel of the second part whose index is a bit short.
const TWO: [(u16, u8); 64] = [
    (0xcccc, 15), (0x8888, 15), (0xeeee, 15), (0xecc8, 15), (0xc880, 15), (0xfeec, 15), (0xfec8, 15), (0xec80, 15),
    (0xc800, 15), (0xffec, 15), (0xfe80, 15), (0xe800, 15), (0xffe8, 15), (0xff00, 15), (0xfff0, 15), (0xf000, 15),
    (0xf710, 15), (0x008e, 2), (0x7100, 8), (0x08ce, 2), (0x008c, 2), (0x7310, 8), (0x3100, 8), (0x8cce, 15),
    (0x088c, 2), (0x3110, 8), (0x6666, 2), (0x366c, 2), (0x17e8, 8), (0x0ff0, 8), (0x718e, 2), (0x399c, 2),
    (0xaaaa, 15), (0xf0f0, 15), (0x5a5a, 6), (0x33cc, 8), (0x3c3c, 2), (0x55aa, 8), (0x9696, 15), (0xa55a, 15),
    (0x73ce, 2), (0x13c8, 8), (0x324c, 2), (0x3bdc, 2), (0x6996, 2), (0xc33c, 15), (0x9966, 15), (0x0660, 6),
    (0x0272, 6), (0x04e4, 2), (0x4e40, 6), (0x2720, 8), (0xc936, 15), (0x936c, 15), (0x39c6, 2), (0x639c, 2),
    (0x9336, 15), (0x9cc6, 15), (0x817e, 15), (0xe718, 15), (0xccf0, 15), (0x0fcc, 2), (0x7744, 2), (0xee22, 15),
];

/// Those of three, two bits a texel; and the texels of the second and third part.
const THREE: [(u32, u8, u8); 64] = [
    (0xaa685050, 3, 15), (0x6a5a5040, 3, 8), (0x5a5a4200, 15, 8), (0x5450a0a8, 15, 3), (0xa5a50000, 8, 15), (0xa0a05050, 3, 15),
    (0x5555a0a0, 15, 3), (0x5a5a5050, 15, 8), (0xaa550000, 8, 15), (0xaa555500, 8, 15), (0xaaaa5500, 6, 15), (0x90909090, 6, 15),
    (0x94949494, 6, 15), (0xa4a4a4a4, 5, 15), (0xa9a59450, 3, 15), (0x2a0a4250, 3, 8), (0xa5945040, 3, 15), (0x0a425054, 3, 8),
    (0xa5a5a500, 8, 15), (0x55a0a0a0, 15, 3), (0xa8a85454, 3, 15), (0x6a6a4040, 3, 8), (0xa4a45000, 6, 15), (0x1a1a0500, 10, 8),
    (0x0050a4a4, 5, 3), (0xaaa59090, 8, 15), (0x14696914, 8, 6), (0x69691400, 6, 10), (0xa08585a0, 8, 15), (0xaa821414, 5, 15),
    (0x50a4a450, 15, 10), (0x6a5a0200, 15, 8), (0xa9a58000, 8, 15), (0x5090a0a8, 15, 3), (0xa8a09050, 3, 15), (0x24242424, 5, 10),
    (0x00aa5500, 6, 10), (0x24924924, 10, 8), (0x24499224, 8, 9), (0x50a50a50, 15, 10), (0x500aa550, 15, 6), (0xaaaa4444, 3, 15),
    (0x66660000, 15, 8), (0xa5a0a5a0, 5, 15), (0x50a050a0, 15, 3), (0x69286928, 15, 6), (0x44aaaa44, 15, 6), (0x66666600, 15, 8),
    (0xaa444444, 3, 15), (0x54a854a8, 15, 3), (0x95809580, 5, 15), (0x96969600, 5, 15), (0xa85454a8, 5, 15), (0x80959580, 8, 15),
    (0xaa141414, 5, 15), (0x96960000, 10, 15), (0xaaaa1414, 5, 15), (0xa05050a0, 10, 15), (0xa0a5a5a0, 8, 15), (0x96000000, 13, 15),
    (0x40804080, 15, 3), (0xa9a8a9a8, 12, 15), (0xaaaaaa44, 3, 15), (0x2a4a5254, 3, 8),
];

/// Blocks the chip was asked about (chip/viewcases.py blocks), each beside the usual rounding that would miss.
#[test]
fn blocks_read_as_the_chip_reads_them() {
    let f = |x: Option<u32>| f32::from_bits(x.unwrap());
    // BC1, ends 0xf800 (255, 0, 0) and 0x001f (0, 0, 255), index 2: two thirds and one third in 64ths
    let red = [0x00, 0xf8, 0x1f, 0x00, 0b10, 0, 0, 0];
    let c = Block::One.read(&red, 0, false);
    assert_eq!([c[0], c[1], c[2], c[3]].map(|x| (f(x) * 255.0).round() as u32), [171, 0, 84, 255]);
    assert_ne!((255 * 2 + 1) / 3, 171, "planted: thirds must differ");
    // the first end below the second: index 3 is nothing at all
    assert_eq!(Block::One.read(&[0x1f, 0, 0, 0xf8, 0b11, 0, 0, 0], 0, false), [Some(0); 4]);
    // BC4, ends 75 and 221, index 5: 51/64 of the way, kept in 64ths of a 255th (the chip: 0x3f401818)
    let four = [75, 221, 0b101, 0, 0, 0, 0, 0];
    let x = f(Block::Four { signed: false }.read(&four, 0, false)[0]);
    assert!((f64::from(x) * 255.0 * 64.0 - 12246.0).abs() < 0.01);
    assert_ne!((75.0 + 4.0 * 221.0) / 5.0, 12246.0 / 64.0, "planted: fifths must differ");
    // signed: -128 reads as -127, which is -1
    assert_eq!(f(Block::Four { signed: true }.read(&[0x80, 0x7f, 0, 0, 0, 0, 0, 0], 0, false)[0]), -1.0);
    // BC7 of no mode, BC6H of a mode that is none: zeros
    assert_eq!(Block::Seven.read(&[0; 16], 3, false), [Some(0); 4]);
    assert_eq!(Block::Six { signed: false }.read(&[0x13; 16], 3, false)[..3], [Some(0); 3]);
}
