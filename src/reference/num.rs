//! The reference's arithmetic: every half and single result as an exact number in integers,
//! rounded once. No host float takes part where a rounding could show.
//!
//! Rules: AMD, "RDNA 2" Instruction Set Architecture (30 November 2020), chapters 3.5, 6.2.2,
//! 6.4 and 12; IEEE 754 where it is silent. What neither says is marked U_Lim.
//!
//! What a NaN result holds is a real RDNA 2 chip's answer (gfx1036, `igpu_tests.rs`; the guide is
//! silent): the first NaN among the operands goes through with its sign and payload, also a
//! signalling one (IEEE mode off); an operation without one that has no answer gives a quiet NaN
//! of negative sign; a narrower format keeps the payload's top bits and sets the quiet one. That
//! the console's chip does the same is not proven (U_Lim): [`other_nan`] shows what hangs on it.

/// A binary format: precision with the hidden bit, the least and the greatest exponent of a
/// normal number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fmt {
    pub p: u32,
    pub emin: i32,
    pub emax: i32,
}

pub const F16: Fmt = Fmt { p: 11, emin: -14, emax: 15 };
pub const F32: Fmt = Fmt { p: 24, emin: -126, emax: 127 };
pub const F64: Fmt = Fmt { p: 53, emin: -1022, emax: 1023 };

impl Fmt {
    fn mant(self) -> u32 {
        self.p - 1
    }
    fn exp_bits(self) -> u64 {
        (2 * self.emax + 1) as u64
    }
    pub fn sign(self) -> u64 {
        (self.exp_bits() + 1) << self.mant()
    }
    pub fn inf(self) -> u64 {
        self.exp_bits() << self.mant()
    }
    fn max(self) -> u64 {
        self.inf() - 1
    }
    /// The NaN an operation makes of operands that are none.
    pub fn nan(self) -> u64 {
        round(MADE, self, 0, false)
    }
    pub fn is_nan(self, bits: u64) -> bool {
        bits & (self.sign() - 1) > self.inf()
    }
    pub fn is_zero(self, bits: u64) -> bool {
        bits & (self.sign() - 1) == 0
    }
    pub fn is_denormal(self, bits: u64) -> bool {
        let m = bits & (self.sign() - 1);
        m != 0 && m >> self.mant() == 0
    }
    pub fn one(self) -> u64 {
        (self.emax as u64) << self.mant()
    }
}

thread_local! {
    static OTHER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

thread_local! {
    /// [`fma_twice`]: a single's fused multiply-add rounds its product first.
    static TWICE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// What `f` gives where each single-precision fused multiply-add (`v_fma_f32`, `v_fmac_f32`,
/// `v_fmaak_f32`, `v_fmamk_f32`) rounds its product before the sum, as a device may run DXIL's
/// `FMad` (the translation's form of them; D3D lets it round once or twice). Not the console's
/// rule: the device's, to tell a device's rounding from a program's own difference
/// (seen in a comparison of whole programs).
pub fn fma_twice<T>(f: impl FnOnce() -> T) -> T {
    TWICE.set(true);
    let x = f();
    TWICE.set(false);
    x
}

/// Whether [`fma_twice`] is on.
pub(crate) fn twice() -> bool {
    TWICE.get()
}

thread_local! {
    /// The seed of [`nudged`] (0: none), and how many results it has moved.
    static NUDGE: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// What `f` gives where each result whose last places no source settles (the functions of
/// `vector.rs`'s `inexact`, a filtered sample's place and sum) is moved by about a last place,
/// up, down or not, by `seed` and the order it is met in. Many seeds show how far the open rules
/// alone move a program's output.
pub fn nudged<T>(seed: u32, f: impl FnOnce() -> T) -> T {
    NUDGE.set((seed.into(), 0));
    let x = f();
    NUDGE.set((0, 0));
    x
}

/// The next such move: -1, 0 or 1; 0 outside [`nudged`].
pub(crate) fn nudge() -> f64 {
    let (seed, n) = NUDGE.get();
    if seed == 0 {
        return 0.0;
    }
    NUDGE.set((seed, n + 1));
    let mut z = (seed << 40 | n).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ z >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ z >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ z >> 31) % 3) as f64 - 1.0
}

/// What `f` gives while every NaN result has each bit of its sign and payload the other way: a bit
/// of a result that differs from the plain run's hangs on the chip's way with NaNs, which no
/// document settles for the console.
pub fn other_nan<T>(f: impl FnOnce() -> T) -> T {
    OTHER.set(true);
    let x = f();
    OTHER.set(false);
    x
}

/// The ways the calling thread has the interpreter take ([`other_nan`], [`fma_twice`], `bvh::other_order`), for another
/// thread that does a part of its work.
#[derive(Clone, Copy)]
pub struct Ways {
    nan: bool,
    twice: bool,
    order: bool,
}

pub fn ways() -> Ways {
    Ways { nan: OTHER.get(), twice: TWICE.get(), order: super::bvh::is_other() }
}

impl Ways {
    /// What `f` gives in these ways.
    pub fn within<T>(self, f: impl FnOnce() -> T) -> T {
        let was = (OTHER.replace(self.nan), TWICE.replace(self.twice));
        let x = if self.order { super::bvh::other_order(f) } else { f() };
        OTHER.set(was.0);
        TWICE.set(was.1);
        x
    }
}

/// MODE's round modes: 0 nearest even, 1 to +infinity, 2 to -infinity, 3 toward zero.
pub type Round = u8;

/// What a NaN holds: its sign, its fraction with the top bit at 51 (a double's), and the
/// precision of the format it was read in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Payload {
    pub neg: bool,
    pub frac: u64,
    pub p: u32,
}

/// The NaN of an operation that has no answer.
pub const MADE: Num = Nan(Payload { neg: true, frac: 1 << 51, p: 0 });

/// A value without rounding: a finite one is `(-1)^neg * m * 2^e`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Num {
    Nan(Payload),
    Inf(bool),
    Fin { neg: bool, m: u128, e: i32 },
}

use Num::{Fin, Inf, Nan};

/// The value of `bits`; with `flush` a denormal is a zero of its sign.
pub fn value(bits: u64, f: Fmt, flush: bool) -> Num {
    let neg = bits & f.sign() != 0;
    let field = bits >> f.mant() & f.exp_bits();
    let frac = bits & ((1 << f.mant()) - 1);
    if field == f.exp_bits() {
        return if frac == 0 { Inf(neg) } else { Nan(Payload { neg, frac: frac << (52 - f.mant()), p: f.p }) };
    }
    let least = f.emin - f.mant() as i32;
    match field {
        0 => Fin { neg, m: if flush { 0 } else { frac.into() }, e: least },
        _ => Fin { neg, m: (frac | 1 << f.mant()).into(), e: least + field as i32 - 1 },
    }
}

/// `x` in `f`, rounded once; with `flush` a denormal result is a zero of its sign. A result is one
/// where its value, rounded as if the exponent had no end, is under the least normal number (the
/// chip's answer: products, fused sums and both narrowing conversions).
pub fn round(x: Num, f: Fmt, mode: Round, flush: bool) -> u64 {
    let sign = |neg: bool| if neg { f.sign() } else { 0 };
    let (neg, m, e) = match x {
        Nan(n) => {
            let quiet = if n.p > f.p { 1 << 51 } else { 0 };
            let bits = sign(n.neg) | f.inf() | (n.frac | quiet) >> (52 - f.mant());
            // (the same class, every other bit turned)
            return if OTHER.get() { bits ^ f.sign() ^ ((1 << (f.mant() - 1)) - 1) } else { bits };
        }
        Inf(neg) => return sign(neg) | f.inf(),
        Fin { neg, m, e } => (neg, m, e),
    };
    if m == 0 {
        return sign(neg);
    }
    let top = 127 - m.leading_zeros() as i32 + e;
    let mut q = if flush { top } else { top.max(f.emin) } - f.mant() as i32;
    let shift = q - e;
    let (mut sig, over, tie) = if shift <= 0 {
        (m << -shift, false, false)
    } else if shift > 127 {
        (0, false, false)
    } else {
        let rest = m & ((1 << shift) - 1);
        let half = 1u128 << (shift - 1);
        (m >> shift, rest > half, rest == half)
    };
    let inexact = shift > 127 || shift > 0 && m & ((1 << shift) - 1) != 0;
    let up = match mode {
        0 => over || tie && sig & 1 == 1,
        1 => inexact && !neg,
        2 => inexact && neg,
        _ => false,
    };
    sig += u128::from(up);
    if sig >> f.p != 0 {
        sig >>= 1;
        q += 1;
    }
    if sig >> f.mant() == 0 {
        // (a zero, or a denormal: `q` is the least exponent's)
        return sign(neg) | sig as u64;
    }
    let exp = q + f.mant() as i32;
    if exp < f.emin {
        return sign(neg);
    }
    if exp > f.emax {
        let away = match mode {
            0 => true,
            1 => !neg,
            2 => neg,
            _ => false,
        };
        return sign(neg) | if away { f.inf() } else { f.max() };
    }
    let field = (exp - f.emin + 1) as u64;
    sign(neg) | field << f.mant() | sig as u64 & ((1 << f.mant()) - 1)
}

pub fn neg(x: Num) -> Num {
    match x {
        Nan(n) => Nan(Payload { neg: !n.neg, ..n }),
        Inf(n) => Inf(!n),
        Fin { neg, m, e } => Fin { neg: !neg, m, e },
    }
}

/// The exact product (of two doubles at most: 106 bits).
pub fn mul(a: Num, b: Num) -> Num {
    match (a, b) {
        (Nan(n), _) | (_, Nan(n)) => Nan(n),
        (Inf(x), Inf(y)) => Inf(x != y),
        (Inf(x), Fin { neg, m, .. }) | (Fin { neg, m, .. }, Inf(x)) => {
            if m == 0 {
                MADE
            } else {
                Inf(x != neg)
            }
        }
        (Fin { neg: x, m, e }, Fin { neg: y, m: n, e: f }) => Fin { neg: x != y, m: m * n, e: e + f },
    }
}

/// The exact sum, or one that rounds as it in every mode: operands of at most 106 bits, the
/// result rounded to at most 53. `mode` gives the sign of an exact zero.
pub fn add(a: Num, b: Num, mode: Round) -> Num {
    let (x, y) = match (a, b) {
        (Nan(n), _) | (_, Nan(n)) => return Nan(n),
        (Inf(x), Inf(y)) => return if x == y { Inf(x) } else { MADE },
        (Inf(x), _) | (_, Inf(x)) => return Inf(x),
        (Fin { neg: x, m, e }, Fin { neg: y, m: n, e: f }) => ((x, m, e), (y, n, f)),
    };
    match (x.1, y.1) {
        (0, 0) => return Fin { neg: if x.0 == y.0 { x.0 } else { mode == 2 }, m: 0, e: 0 },
        (0, _) => return b,
        (_, 0) => return a,
        _ => {}
    }
    // Each with its top bit at 125.
    let wide = |(neg, m, e): (bool, u128, i32)| {
        let s = m.leading_zeros() as i32 - 2;
        assert!(s >= 20, "an operand of more than 106 bits");
        (neg, m << s, e - s)
    };
    let (x, y) = (wide(x), wide(y));
    let (hi, lo) = if (x.2, x.1) >= (y.2, y.1) { (x, y) } else { (y, x) };
    let gap = (hi.2 - lo.2) as u32;
    // The lower one at the upper one's place; what falls off the end is kept as a one in the
    // last place. (Up to a gap of 19 nothing does; past that the sum's top is at 124 at
    // least, so the last place is far under every place a rounding looks at.)
    let cut = |m: u128| if gap > 127 { 1 } else { m >> gap | u128::from(m & ((1 << gap) - 1) != 0) };
    let (h, l, e) = (hi.1, cut(lo.1), hi.2);
    if hi.0 == lo.0 {
        return Fin { neg: hi.0, m: h + l, e };
    }
    let m = h - l;
    Fin { neg: if m == 0 { mode == 2 } else { hi.0 }, m, e }
}

/// `x * 2^k`.
pub fn scale(x: Num, k: i32) -> Num {
    match x {
        Fin { neg, m, e } => Fin { neg, m, e: e.saturating_add(k.clamp(-100_000, 100_000)) },
        x => x,
    }
}

/// The whole part toward zero of a finite value's magnitude, and whether a part was cut.
/// (A magnitude of 2^100 or more is given as 2^100.)
pub fn whole(m: u128, e: i32) -> (u128, bool) {
    let top = 128 - m.leading_zeros() as i32 + e;
    if m == 0 {
        (0, false)
    } else if top > 100 {
        (1 << 100, false)
    } else if e >= 0 {
        (m << e, false)
    } else if e <= -128 {
        (0, true)
    } else {
        (m >> -e, m & ((1 << -e) - 1) != 0)
    }
}

/// `x` as an integer toward zero, or with `floor` downward; saturated to `lo..=hi`, 0 for NaN.
pub fn to_int(x: Num, floor: bool, lo: i64, hi: i64) -> i64 {
    match x {
        Nan(_) => 0,
        Inf(neg) => if neg { lo } else { hi },
        Fin { neg, m, e } => {
            let (w, cut) = whole(m, e);
            let w = w as i128;
            let v = if neg { -w - i128::from(floor && cut) } else { w };
            v.clamp(lo.into(), hi.into()) as i64
        }
    }
}

/// How `integral` takes a value to a whole number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Whole {
    Trunc,
    Floor,
    Ceil,
    /// Nearest, ties to even.
    Even,
}

/// `x` as a whole number of its own sign (so -0.5 rounds up to -0).
pub fn integral(x: Num, how: Whole) -> Num {
    let Fin { neg, m, e } = x else { return x };
    if e >= 0 || m == 0 {
        return x;
    }
    let (w, cut) = whole(m, e);
    let up = match how {
        Whole::Trunc => false,
        Whole::Floor => neg && cut,
        Whole::Ceil => !neg && cut,
        Whole::Even => {
            // the part cut, against a half
            if e < -127 {
                false
            } else {
                let rest = m & ((1u128 << -e) - 1);
                let half = 1u128 << (-e - 1);
                rest > half || rest == half && w & 1 == 1
            }
        }
    };
    Fin { neg, m: w + u128::from(up), e: 0 }
}

/// A whole number as a value.
pub fn int(v: i64) -> Num {
    Fin { neg: v < 0, m: v.unsigned_abs().into(), e: 0 }
}

/// Order of two values that are not NaN.
pub fn cmp(a: Num, b: Num) -> std::cmp::Ordering {
    use std::cmp::Ordering::{Equal, Greater, Less};
    match add(a, neg(b), 0) {
        // (equal infinities)
        Nan(_) => Equal,
        Inf(n) => if n { Less } else { Greater },
        Fin { m: 0, .. } => Equal,
        Fin { neg, .. } => if neg { Less } else { Greater },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed sequence (xorshift), so that a failure comes again.
    struct Seq(u64);
    impl Seq {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// A single with edge exponents more often than chance gives them.
        fn f32(&mut self) -> u32 {
            let r = self.next();
            match r >> 60 {
                0 => [0, 0x8000_0000, 1, 0x807f_ffff, 0x0080_0000, 0x7f7f_ffff, 0x7f80_0000, 0xff80_0000][(r & 7) as usize],
                1..=4 => (r as u32 & 0x807f_ffff) | (112 + (r >> 32 & 31) as u32) << 23,
                _ => r as u32,
            }
        }
    }

    fn same(a: u64, b: u64, f: Fmt) -> bool {
        a == b || f.is_nan(a) && f.is_nan(b)
    }

    /// Against the processor's own single arithmetic (one IEEE rounding to nearest, denormals
    /// kept): sums, products and fused multiply-adds, and against a planted fault.
    #[test]
    fn singles_round_as_ieee_does() {
        let mut s = Seq(0x9e37_79b9_7f4a_7c15);
        let mut twice = 0;
        for _ in 0..2_000_000 {
            let (a, b, c) = (s.f32(), s.f32(), s.f32());
            let v = |x: u32| value(x.into(), F32, false);
            let f = f32::from_bits;
            let r = |x| round(x, F32, 0, false);
            assert!(same(r(add(v(a), v(b), 0)), (f(a) + f(b)).to_bits().into(), F32), "{a:#x} + {b:#x}");
            assert!(same(r(mul(v(a), v(b))), (f(a) * f(b)).to_bits().into(), F32), "{a:#x} * {b:#x}");
            let fused = r(add(mul(v(a), v(b)), v(c), 0));
            assert!(same(fused, f(a).mul_add(f(b), f(c)).to_bits().into(), F32), "{a:#x} * {b:#x} + {c:#x}");
            // Must differ somewhere: the product rounded first.
            twice += u32::from(!same(fused, (f(a) * f(b) + f(c)).to_bits().into(), F32));
            let order = f(a).partial_cmp(&f(b));
            if let Some(o) = order {
                assert_eq!(cmp(v(a), v(b)), o, "{a:#x} {b:#x}");
            }
        }
        assert!(twice > 1000, "two roundings never showed ({twice})");
    }

    /// Doubles the same way: sums, products and fused multiply-adds of near exponents (where
    /// sums cancel) and far ones.
    #[test]
    fn doubles_round_as_ieee_does() {
        let mut s = Seq(0x1234_5678_9abc_def1);
        let mut twice = 0;
        for k in 0..1_000_000u32 {
            let mut one = |near: bool| {
                let r = s.next();
                let exp = if near { 1023 - 3 + (r >> 52) % 7 } else { (r >> 52) % 2048 };
                r & 0x800f_ffff_ffff_ffff | exp << 52
            };
            let near = k % 4 != 0;
            let (a, b) = (one(near), one(near));
            // (every eighth: c so near -a*b that the top half of the product cancels)
            let c = if k % 8 == 1 { (-(f64::from_bits(a) * f64::from_bits(b))).to_bits() ^ u64::from(k & 16) } else { one(near) };
            let v = |x: u64| value(x, F64, false);
            let f = f64::from_bits;
            let r = |x| round(x, F64, 0, false);
            assert!(same(r(add(v(a), v(b), 0)), (f(a) + f(b)).to_bits(), F64), "{a:#x} + {b:#x}");
            assert!(same(r(mul(v(a), v(b))), (f(a) * f(b)).to_bits(), F64), "{a:#x} * {b:#x}");
            let fused = r(add(mul(v(a), v(b)), v(c), 0));
            assert!(same(fused, f(a).mul_add(f(b), f(c)).to_bits(), F64), "{a:#x} * {b:#x} + {c:#x}");
            twice += u32::from(!same(fused, (f(a) * f(b) + f(c)).to_bits(), F64));
        }
        assert!(twice > 1000, "two roundings never showed ({twice})");
    }

    /// Halves: every half back and forth, and sums and products against the same in double,
    /// which holds them exactly, rounded once by [`half_of`].
    #[test]
    fn halves_round_once() {
        for h in 0..=0xffffu64 {
            if !F16.is_nan(h) {
                assert_eq!(round(value(h, F16, false), F16, 0, false), h);
                let wide = round(value(h, F16, false), F32, 0, false);
                assert_eq!(round(value(wide, F32, false), F16, 3, false), h);
            }
        }
        let mut s = Seq(77);
        for _ in 0..500_000 {
            let r = s.next();
            let (a, b, c) = (r & 0xffff, r >> 16 & 0xffff, r >> 32 & 0xffff);
            let v = |x| value(x, F16, false);
            let d = |x| f64::from(f32::from_bits(round(v(x), F32, 0, false) as u32));
            // (a product of 22 bits and a half 40 places away are exact in 53 bits or the sum
            // keeps every bit a rounding to 11 looks at)
            let exact = d(a) * d(b) + d(c);
            assert!(same(round(add(mul(v(a), v(b)), v(c), 0), F16, 0, false), half_of(exact), F16), "{a:#x} {b:#x} {c:#x}");
        }
    }

    /// A double to the nearest half, ties to even, by search among all halves.
    fn half_of(x: f64) -> u64 {
        if x.is_nan() {
            return F16.nan();
        }
        let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
        let a = x.abs();
        let of = |h: u64| {
            let (e, m) = ((h >> 10) as i32, (h & 1023) as f64);
            if e == 0 { m * 2f64.powi(-24) } else { (1024.0 + m) * 2f64.powi(e - 25) }
        };
        if a >= 65520.0 {
            return sign | 0x7c00;
        }
        // The greatest half not above `a`.
        let (mut lo, mut hi) = (0u64, 0x7c00u64);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if of(mid) <= a { lo = mid } else { hi = mid }
        }
        let (below, above) = (a - of(lo), of(lo + 1) - a);
        sign | if below < above || below == above && lo & 1 == 0 { lo } else { lo + 1 }
    }

    #[test]
    fn round_modes_flushing_and_integers() {
        let third = add(mul(int(1), Num::Fin { neg: false, m: 0x5555_5555, e: -32 }), int(0), 0);
        let r = |mode| round(third, F32, mode, false);
        assert_eq!((r(1) - r(2), r(3)), (1, r(2)), "up and down are neighbours, toward zero is down");
        assert_eq!(round(neg(third), F32, 3, false) & 0x7fff_ffff, r(3));
        // Overflow: to infinity or to the greatest number, by mode and sign.
        let big = scale(int(1), 200);
        assert_eq!([0, 1, 2, 3].map(|m| round(big, F32, m, false)), [0x7f80_0000, 0x7f80_0000, 0x7f7f_ffff, 0x7f7f_ffff]);
        assert_eq!([0, 1, 2, 3].map(|m| round(neg(big), F32, m, false)), [0xff80_0000, 0xff7f_ffff, 0xff80_0000, 0xff7f_ffff]);
        // Denormals, kept and flushed, in and out.
        assert_eq!(round(value(0x8000_0001, F32, false), F32, 0, false), 0x8000_0001);
        assert_eq!(round(value(0x8000_0001, F32, true), F32, 0, false), 0x8000_0000);
        assert_eq!(round(value(0x8000_0001, F32, false), F32, 0, true), 0x8000_0000);
        // An exact zero's sign.
        assert_eq!(add(int(1), int(-1), 0), Num::Fin { neg: false, m: 0, e: add_e() });
        let v = |x: f32| value(x.to_bits().into(), F32, false);
        assert_eq!((to_int(v(-1.5), false, i64::MIN, i64::MAX), to_int(v(-1.5), true, i64::MIN, i64::MAX)), (-1, -2));
        assert_eq!((to_int(v(3e9), false, -1 << 31, (1 << 31) - 1), to_int(v(f32::NAN), false, 0, 9)), ((1 << 31) - 1, 0));
        for x in [-2.5f32, -1.5, -0.5, -0.25, 0.0, 0.25, 0.5, 1.5, 2.5, 1e10, 1e-30] {
            let i = |h| f32::from_bits(round(integral(v(x), h), F32, 0, false) as u32).to_bits();
            assert_eq!(i(Whole::Floor), x.floor().to_bits(), "floor {x}");
            assert_eq!(i(Whole::Ceil), x.ceil().to_bits(), "ceil {x}");
            assert_eq!(i(Whole::Trunc), x.trunc().to_bits(), "trunc {x}");
            assert_eq!(i(Whole::Even), x.round_ties_even().to_bits(), "even {x}");
        }
    }

    /// (the exponent an exact zero of `1 - 1` carries; its value does not matter)
    fn add_e() -> i32 {
        match add(int(1), int(-1), 0) {
            Num::Fin { e, .. } => e,
            _ => unreachable!(),
        }
    }
}
