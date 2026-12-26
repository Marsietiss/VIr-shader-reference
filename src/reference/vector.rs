//! Vector ALU: VOP1, VOP2, VOPC, VOP3, VOP3P, with SDWA and DPP.

use super::num::{self, F16, F32, F64, Fmt, Num, Whole, add, int, integral, mul, neg, round, to_int, value};
use super::run::{EXEC, Machine, VCC, R, Wave, inline_f32};
use super::scalar::{compare, index};
use super::table;
use crate::gfx10::{Dpp, Encoding, Instruction, Operand, Valu};

/// How an operand is read: its width, and which constants and modifiers it takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ty {
    B16,
    B32,
    B64,
    F(Fmt),
}

impl Ty {
    fn of(word: &str) -> R<Ty> {
        Ok(match word {
            "f16" => Ty::F(F16),
            "f32" => Ty::F(F32),
            "f64" => Ty::F(F64),
            "b16" | "i16" | "u16" => Ty::B16,
            "b32" | "i32" | "u32" | "i24" | "u24" | "u8" | "i8" | "i4" | "u4" => Ty::B32,
            "b64" | "i64" | "u64" => Ty::B64,
            _ => return Err(format!("an operand of type {word}")),
        })
    }
    fn half(self) -> bool {
        matches!(self, Ty::B16 | Ty::F(F16))
    }
}

/// The types of the sources of `name`.
fn types(name: &str) -> R<[Ty; 3]> {
    let last = name.rsplit('_').next().unwrap_or("");
    Ok(match name {
        // (raw bits, with a float's sign modifiers)
        "v_mov_b32" | "v_cndmask_b32" => [Ty::F(F32); 3],
        "v_ldexp_f32" => [Ty::F(F32), Ty::B32, Ty::B32],
        // (the low half of the count, by its sign)
        "v_ldexp_f16" => [Ty::F(F16), Ty::B16, Ty::B16],
        "v_ldexp_f64" => [Ty::F(F64), Ty::B32, Ty::B32],
        "v_mad_u64_u32" | "v_mad_i64_i32" => [Ty::B32, Ty::B32, Ty::B64],
        "v_qsad_pk_u16_u8" | "v_mqsad_pk_u16_u8" => [Ty::B64, Ty::B32, Ty::B64],
        // (two halves to a dword)
        "v_sad_u16" | "v_sat_pk_u8_i16" | "v_dot2_i32_i16" | "v_dot2_u32_u16" | "v_dot2c_f32_f16" => [Ty::B32; 3],
        "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => [Ty::B32, Ty::B64, Ty::B64],
        "v_mad_u32_u16" | "v_mad_i32_i16" => [Ty::B16, Ty::B16, Ty::B32],
        "v_cvt_pk_u8_f32" => [Ty::F(F32), Ty::B32, Ty::B32],
        "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => [Ty::F(F32); 3],
        n if n.contains("_class_") => [Ty::of(last)?, Ty::B32, Ty::B32],
        n if n.starts_with("v_cvt_f32_ubyte") => [Ty::B32; 3],
        // (`v_cvt_<to>_<from>`: the last word is the source's)
        _ => [Ty::of(last)?; 3],
    })
}

/// Whether the result is 16 bits that leave the register's other half as it was.
fn half_result(name: &str) -> bool {
    match name {
        "v_cvt_f16_f32" | "v_cvt_f16_i16" | "v_cvt_f16_u16" | "v_cvt_i16_f16" | "v_cvt_u16_f16" => true,
        "v_cvt_norm_i16_f16" | "v_cvt_norm_u16_f16" => true,
        "v_sad_u16" | "v_sat_pk_u8_i16" | "v_dot2_i32_i16" | "v_dot2_u32_u16" | "v_dot2_f32_f16" | "v_dot2c_f32_f16" => false,
        "v_pack_b32_f16" => false,
        n if n.starts_with("v_cvt_") || n.starts_with("v_mad_u32_") || n.starts_with("v_mad_i32_") => false,
        n => ["f16", "b16", "i16", "u16"].iter().any(|t| n.ends_with(t)),
    }
}

/// MODE's rules for a format: round mode, denormal inputs flushed, denormal results flushed.
pub(super) fn rules(mode: u32, f: Fmt) -> (u8, bool, bool) {
    let (r, d) = if f == F32 { (mode & 3, mode >> 4 & 3) } else { (mode >> 2 & 3, mode >> 6 & 3) };
    (r as u8, d & 1 == 0, d & 2 == 0)
}

/// A result before its output modifier, clamp and rounding.
enum Out {
    Bits(u64),
    Float(Num, Fmt),
    /// A float the operation passes on without flushing its denormals, whatever MODE says.
    Kept(Num, Fmt),
    /// A result of the unit for roots, logarithms and turns: rounded to nearest and, a single,
    /// flushed, whatever MODE says.
    Table(Num, Fmt),
    /// A whole number the clamp and the output modifier do not change.
    Plain(u32),
    /// Two halves, passed on as they are but for the clamp.
    Halves([Num; 2]),
    /// A whole number before it is cut to so many bits, or with the clamp held within them, by
    /// sign or without one.
    Whole(i128, u32, bool),
}

/// Rounds a float result as MODE says, with the output modifier and the clamp.
pub(super) fn finish(mode: u32, x: Num, f: Fmt, omod: u8, clamp: bool) -> u64 {
    let (r, _, flush) = rules(mode, f);
    finished(mode, x, f, omod, clamp, r, flush)
}

fn finished(mode: u32, x: Num, f: Fmt, omod: u8, clamp: bool, r: u8, flush: bool) -> u64 {
    let mut bits = round(x, f, r, flush);
    // (6.2.2: ignored while the mode keeps denormal results or the IEEE bit is set; -0 to +0. That
    // it takes the result already rounded and flushed is the chip's answer, and that a number
    // it makes too small keeps its sign)
    if omod != 0 && rules(mode, f).2 && mode >> 9 & 1 == 0 {
        let y = value(bits, f, true);
        bits = match y {
            Num::Fin { m: 0, .. } => 0,
            y => round(num::scale(y, [0, 1, 2, -1][usize::from(omod & 3)]), f, r, true),
        };
    }
    if clamp {
        bits = match bits {
            b if f.is_nan(b) => if mode >> 8 & 1 == 1 { 0 } else { b },
            b if b & f.sign() != 0 => 0,
            b => b.min(f.one()),
        };
    }
    bits
}

/// The inline float constant `code` (240 to 248) as a double's bits.
pub(super) fn double(code: u8) -> u64 {
    if code == 248 { 0x3fc4_5f30_6dc9_c882 } else { f64::from(f32::from_bits(inline_f32(code))).to_bits() }
}

/// The inline float constant `code` as an operand of type `ty`.
fn inline(code: u8, ty: Ty) -> R<u64> {
    let single = inline_f32(code);
    Ok(match ty {
        Ty::B32 | Ty::F(F32) => single.into(),
        // (1/2pi is rounded from the exact value in each format)
        Ty::F(F16) if code == 248 => 0x3118,
        Ty::F(F16) => round(value(single.into(), F32, false), F16, 0, false),
        Ty::B64 | Ty::F(_) => double(code),
        Ty::B16 => return Err("a float constant in a 16-bit whole operand".to_owned()),
    })
}

/// The bits of source `op` in `lane`, without selects and modifiers.
fn raw(w: &Wave, op: &Operand, lane: usize, ty: Ty) -> R<u64> {
    Ok(match *op {
        Operand::Vector { reg, dwords } => {
            let lo = u64::from(w.vreg(reg.into())[lane]);
            if dwords == 2 { lo | u64::from(w.vreg(usize::from(reg) + 1)[lane]) << 32 } else { lo }
        }
        Operand::Const(c @ 240..=248) => inline(c, ty)?,
        Operand::Literal(v) if ty == Ty::F(F64) => u64::from(v) << 32,
        ref op => {
            let v = w.scalar(op, false)?;
            if matches!(ty, Ty::B64 | Ty::F(F64)) { v } else { v & 0xffff_ffff }
        }
    })
}

fn sdwa_select(x: u64, sel: u8, signed: bool) -> R<u64> {
    let (at, n) = match sel {
        0..=3 => (8 * u32::from(sel), 8),
        4 | 5 => (16 * u32::from(sel - 4), 16),
        6 => return Ok(x),
        _ => return Err("a reserved SDWA select".to_owned()),
    };
    let field = (x >> at & ((1 << n) - 1)) as u32;
    Ok(if signed { ((field << (32 - n)) as i32 >> (32 - n)) as u32 } else { field }.into())
}

/// The lane DPP reads for `lane`: `None` past the end of its row.
fn dpp_lane(d: &Dpp, lane: usize) -> R<Option<usize>> {
    let (row, i) = (lane & !15, lane & 15);
    Ok(Some(match *d {
        Dpp::Lanes { sel, .. } => (lane & !7) + (sel >> (3 * (lane & 7)) & 7) as usize,
        Dpp::Row { ctrl, .. } => {
            let n = usize::from(ctrl & 15);
            match ctrl {
                0..=0xff => (lane & !3) + usize::from(ctrl >> (2 * (lane & 3)) & 3),
                0x101..=0x10f if i + n > 15 => return Ok(None),
                0x101..=0x10f => lane + n,
                0x111..=0x11f if i < n => return Ok(None),
                0x111..=0x11f => lane - n,
                0x121..=0x12f => row + (i + 16 - n) % 16,
                0x140 => row + 15 - i,
                0x141 => (lane & !7) + 7 - (lane & 7),
                _ => return Err(format!("the DPP control {ctrl:#x}")),
            }
        }
    }))
}

/// Writes one lane of a VGPR; a register the wave has not drops the write.
pub(super) fn put(w: &mut Wave, reg: usize, lane: usize, v: u32) {
    if let Some(r) = w.v.get_mut(reg) {
        r[lane] = v;
    }
}

pub(super) fn vgpr(op: Option<Operand>) -> R<(usize, u8)> {
    match op {
        Some(Operand::Vector { reg, dwords }) => Ok((reg.into(), dwords)),
        _ => Err("an operand outside the VGPRs".to_owned()),
    }
}

/// The instructions that move whole lanes; `false` where `name` is none of them.
fn lanes(m: &mut Machine, w: &mut Wave, name: &str, v: &Valu) -> R<bool> {
    let on: Vec<usize> = (0..m.lanes).filter(|&l| w.has(l)).collect();
    match name {
        "v_nop" | "v_pipeflush" | "v_clrexcp" => {}
        "v_readfirstlane_b32" => {
            let x = raw(w, &v.src[0], on.first().copied().unwrap_or(0), Ty::B32)?;
            let held = on.iter().map(|&l| raw(w, &v.src[0], l, Ty::B32).map(|x| x as u32)).collect::<R<Vec<_>>>()?;
            super::past::first(w.pc, held.into_iter());
            w.set_op(v.dst, x)?;
        }
        "v_readlane_b32" => {
            let lane = w.scalar(&v.src[1], false)? as usize % m.lanes;
            let x = raw(w, &v.src[0], lane, Ty::B32)?;
            w.set_op(v.dst, x)?;
        }
        "v_writelane_b32" => {
            let lane = w.scalar(&v.src[1], false)? as usize % m.lanes;
            let x = w.scalar(&v.src[0], false)? as u32;
            put(w, vgpr(v.dst)?.0, lane, x);
        }
        "v_permlane16_b32" | "v_permlanex16_b32" => {
            let sel = w.scalar(&v.src[1], false)? & 0xffff_ffff | w.scalar(&v.src[2], false)? << 32;
            let (fi, bound) = (v.opsel & 1 == 1, v.opsel & 2 == 2);
            let (from, to) = (vgpr(Some(v.src[0]))?.0, vgpr(v.dst)?.0);
            let old = *w.vreg(from);
            for &lane in &on {
                let row = lane & !15 ^ if name.contains('x') { 16 } else { 0 };
                let l = row + (sel >> (4 * (lane & 15)) & 15) as usize;
                if fi || w.has(l) {
                    put(w, to, lane, old[l]);
                } else if bound {
                    put(w, to, lane, 0);
                } else {
                    m.open.insert("v_permlane without bound_ctrl reads a lane that is not in EXEC");
                }
            }
        }
        "v_swap_b32" => {
            let (a, b) = (vgpr(v.dst)?.0, vgpr(Some(v.src[0]))?.0);
            for &lane in &on {
                let (x, y) = (w.vreg(a)[lane], w.vreg(b)[lane]);
                put(w, a, lane, y);
                put(w, b, lane, x);
            }
        }
        "v_movrelsd_b32" | "v_movrelsd_2_b32" | "v_swaprel_b32" => {
            // both places moved: by M0 alike, or (`_2`, swaprel) each by its own part of M0
            let m0 = index(w);
            let (s, d) = if name == "v_movrelsd_b32" { (m0, m0) } else { (m0 & 0xff, m0 >> 16 & 0x3ff) };
            let (from, to) = (vgpr(Some(v.src[0]))?.0 + s, vgpr(v.dst)?.0 + d);
            for &lane in &on {
                let (x, y) = (w.vreg(from)[lane], w.vreg(to)[lane]);
                put(w, to, lane, x);
                if name == "v_swaprel_b32" {
                    put(w, from, lane, y);
                }
            }
        }
        "v_movrels_b32" | "v_movreld_b32" => {
            let to = vgpr(v.dst)?.0;
            for &lane in &on {
                if name == "v_movrels_b32" {
                    let x = w.vreg(vgpr(Some(v.src[0]))?.0 + index(w))[lane];
                    put(w, to, lane, x);
                } else {
                    let x = raw(w, &v.src[0], lane, Ty::B32)? as u32;
                    put(w, to + index(w), lane, x);
                }
            }
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Where a lane's first source comes from.
enum From {
    Lane(usize),
    Zero,
    /// The lane is left alone.
    Nowhere,
}

fn from_lane(m: &mut Machine, w: &Wave, d: &Dpp, lane: usize) -> R<From> {
    let place = dpp_lane(d, lane)?.filter(|&l| l < m.lanes);
    let (fi, bound) = match *d {
        Dpp::Row { row_mask, bank_mask, bound_ctrl, fi, .. } => {
            if row_mask >> (lane / 16) & 1 == 0 || bank_mask >> (lane / 4 % 4) & 1 == 0 {
                return Ok(From::Nowhere);
            }
            (fi, bound_ctrl)
        }
        Dpp::Lanes { fi, .. } => (fi, true),
    };
    Ok(match place {
        Some(l) if fi || w.has(l) => From::Lane(l),
        _ if bound => From::Zero,
        place => {
            if place.is_some() {
                m.open.insert("DPP16 without bound_ctrl reads a lane that is not in EXEC");
            }
            From::Nowhere
        }
    })
}

/// Source `i` of a lane: the select, then the sign modifiers.
fn source(w: &Wave, v: &Valu, i: usize, lane: usize, zero: bool, ty: Ty) -> R<u64> {
    let op = &v.src[i];
    let mut x = if zero { 0 } else { raw(w, op, lane, ty)? };
    if let Some(d) = &v.sdwa {
        x = sdwa_select(x, d.src_sel[i.min(1)], d.sext >> i & 1 == 1)?;
    } else if v.opsel >> i & 1 == 1 {
        if !ty.half() || !matches!(op, Operand::Vector { .. } | Operand::Scalar { .. }) {
            return Err("op_sel on an operand that is no half".to_owned());
        }
        x >>= 16;
    }
    if ty.half() {
        x &= 0xffff;
    }
    let (abs, negate) = (v.abs >> i & 1 == 1, v.neg >> i & 1 == 1);
    if abs || negate {
        let Ty::F(f) = ty else { return Err("a float's sign modifier on whole numbers".to_owned()) };
        x = if abs { x & !f.sign() } else { x };
        x = if negate { x ^ f.sign() } else { x };
    }
    Ok(x)
}

pub(super) fn alu(m: &mut Machine, w: &mut Wave, inst: &Instruction, name: &str, v: &Valu) -> R<()> {
    if lanes(m, w, name, v)? {
        return Ok(());
    }
    let ty = types(name)?;
    let packed = inst.encoding == Encoding::Vop3p || name == "v_pk_fmac_f16";
    let compares = name.starts_with("v_cmp");
    let mode = w.mode;
    let mut out: Vec<(usize, u64)> = Vec::with_capacity(m.lanes);
    // A mask is written whole: lanes out of EXEC get 0.
    let mut mask = 0u64;
    for lane in 0..m.lanes {
        if !w.has(lane) {
            continue;
        }
        let (from, zero) = match &v.dpp {
            None => (lane, false),
            Some(d) => match from_lane(m, w, d, lane)? {
                From::Lane(l) => (l, false),
                From::Zero => (lane, true),
                From::Nowhere => continue,
            },
        };
        let mut s = [0u64; 3];
        for i in 0..v.src.len().min(3) {
            s[i] = if i == 2 && (name == "v_cndmask_b32" || name.contains("_ci_")) {
                w.scalar(&v.src[i], false)? >> lane & 1
            } else if packed {
                // (halves, signs and all are the operation's)
                raw(w, &v.src[i], lane, ty[i])?
            } else if i == 0 {
                source(w, v, i, from, zero, ty[i])?
            } else {
                source(w, v, i, lane, false, ty[i])?
            };
        }
        if compares {
            mask |= u64::from(test(mode, name, ty[0], s)?) << lane;
            continue;
        }
        let acc = match v.dst {
            Some(Operand::Vector { reg, .. }) => w.vreg(reg.into())[lane],
            _ => 0,
        };
        let r = if packed {
            packed_op(m, mode, name, v, s, acc)?
        } else {
            // (all ones where VCC is set: a number that is not zero in both formats)
            let acc = if name.starts_with("v_div_fmas_") { (w.lane_mask(VCC) >> lane & 1).wrapping_neg() } else { acc.into() };
            let (r, c) = op(m, mode, name, s, acc, lane)?;
            mask |= u64::from(c) << lane;
            match r {
                Out::Bits(_) if v.clamp || v.omod != 0 => {
                    return Err("a clamp or output modifier on a result that is no float".to_owned());
                }
                Out::Bits(b) => b,
                Out::Plain(x) => x.into(),
                Out::Halves(x) => {
                    let [lo, hi] = x.map(|x| finished(mode, x, F16, 0, v.clamp, 0, false));
                    lo | hi << 16
                }
                Out::Whole(x, n, signed) => whole(x, n, signed, v.clamp),
                Out::Kept(x, f) => finished(mode, x, f, v.omod, v.clamp, rules(mode, f).0, v.omod != 0 && rules(mode, f).2),
                Out::Table(x, f) => finished(mode, x, f, v.omod, v.clamp, 0, f == F32 || rules(mode, f).2),
                Out::Float(x, f) => finish(mode, x, f, v.omod, v.clamp),
            }
        };
        if name == "v_fmac_f16" && v.opsel >> 3 & 1 == 1 {
            m.open.insert("which half v_fmac_f16 adds to under op_sel's fourth bit");
        }
        out.push((lane, r));
    }
    if compares {
        let exec = Operand::Scalar { code: EXEC as u8, dwords: if m.wave64 { 2 } else { 1 } };
        return w.set_op(if name.starts_with("v_cmpx") { Some(exec) } else { v.dst }, mask);
    }
    let (reg, dwords) = vgpr(v.dst)?;
    let half = !packed && half_result(name);
    for (lane, r) in out {
        if dwords == 2 {
            put(w, reg, lane, r as u32);
            put(w, reg + 1, lane, (r >> 32) as u32);
            continue;
        }
        let old = w.vreg(reg)[lane];
        let x = r as u32;
        let x = if let Some(d) = v.sdwa.as_ref().filter(|d| d.dst_sel != 6) {
            let (at, n) = match d.dst_sel {
                s @ 0..=3 => (8 * u32::from(s), 8),
                s => (16 * (u32::from(s) & 1), 16),
            };
            let field = (1u32 << n) - 1;
            match d.dst_unused {
                0 => (x & field) << at,
                // (the sign goes up; below the field are zeros)
                1 => (((x << (32 - n)) as i32 >> (32 - n)) as u32) << at,
                _ => old & !(field << at) | (x & field) << at,
            }
        } else if half && v.sdwa.is_none() {
            if v.opsel & 8 != 0 { old & 0xffff | x << 16 } else { old & 0xffff_0000 | x & 0xffff }
        } else {
            x
        };
        put(w, reg, lane, x);
    }
    if v.carry.is_some() {
        w.set_op(v.carry, mask)?;
    }
    Ok(())
}

/// A whole result in `n` bits: cut, or with the clamp held at the ends of what they hold.
fn whole(x: i128, n: u32, signed: bool, clamp: bool) -> u64 {
    let (lo, hi) = if signed { (-(1i128 << (n - 1)), (1i128 << (n - 1)) - 1) } else { (0, (1i128 << n) - 1) };
    (if clamp { x.clamp(lo, hi) } else { x }) as u64 & if n == 64 { u64::MAX } else { (1 << n) - 1 }
}

/// A vector compare of one lane.
fn test(mode: u32, name: &str, ty: Ty, s: [u64; 3]) -> R<bool> {
    let what = name.trim_start_matches("v_cmpx_").trim_start_matches("v_cmp_");
    let Ty::F(f) = ty else { return compare(what, s[0], s[1]) };
    if what.starts_with("class") {
        let (x, neg) = (s[0] & (f.sign() - 1), s[0] & f.sign() != 0);
        let bit = match x {
            x if f.is_nan(x) => u32::from(x >> (f.p - 2) & 1 == 1),
            x if x == f.inf() => if neg { 2 } else { 9 },
            0 => if neg { 5 } else { 6 },
            x if f.is_denormal(x) => if neg { 4 } else { 7 },
            _ => if neg { 3 } else { 8 },
        };
        return Ok(s[1] >> bit & 1 == 1);
    }
    let (_, flush, _) = rules(mode, f);
    let order = if f.is_nan(s[0]) || f.is_nan(s[1]) {
        None
    } else {
        Some(num::cmp(value(s[0], f, flush), value(s[1], f, flush)))
    };
    use std::cmp::Ordering::{Equal, Greater, Less};
    let is = |o| order == Some(o);
    Ok(match what.split('_').next().unwrap_or("") {
        "f" => false,
        "lt" => is(Less),
        "eq" => is(Equal),
        "le" => is(Less) || is(Equal),
        "gt" => is(Greater),
        "lg" => is(Less) || is(Greater),
        "ge" => is(Greater) || is(Equal),
        "o" => order.is_some(),
        "u" => order.is_none(),
        "nge" => !(is(Greater) || is(Equal)),
        "nlg" => !(is(Less) || is(Greater)),
        "ngt" => !is(Greater),
        "nle" => !(is(Less) || is(Equal)),
        "neq" => !is(Equal),
        "nlt" => !is(Less),
        "tru" => true,
        _ => return Err("not in the reference".to_owned()),
    })
}

/// The lesser or the greater as `v_min_f32` and `v_max_f32` pick it, IEEE mode off: the other
/// one beside a NaN, the first of two NaNs, -0 under +0.
pub(super) fn pick(a: Num, b: Num, max: bool) -> Num {
    use std::cmp::Ordering::Less;
    match (a, b) {
        (x, Num::Nan(_)) | (Num::Nan(_), x) => x,
        (Num::Fin { neg, m: 0, .. }, Num::Fin { m: 0, .. }) => if neg == max { b } else { a },
        _ => if (num::cmp(a, b) == Less) == max { b } else { a },
    }
}

/// One lane's result and its carry.
fn op(m: &mut Machine, mode: u32, name: &str, s: [u64; 3], acc: u64, lane: usize) -> R<(Out, bool)> {
    let [a, b, c] = s;
    let (x, y, z) = (a as u32, b as u32, c as u32);
    let (i, j, k) = (x as i32, y as i32, z as i32);
    let single = |v: u64| value(v & 0xffff_ffff, F32, rules(mode, F32).1);
    let half = |v: u64| value(v & 0xffff, F16, rules(mode, F16).1);
    let double_of = |v: u64| value(v, F64, rules(mode, F64).1);
    let bits = |v: u32| Ok((Out::Bits(v.into()), false));
    let plain = |v: u32| Ok((Out::Plain(v), false));
    let f32_out = |v: Num| Ok((Out::Float(v, F32), false));
    // Conversions and the operations with operands of other types first.
    match name {
        // (the bits, untouched by MODE)
        "v_mov_b32" => return bits(x),
        "v_cndmask_b32" => return bits(if c == 1 { y } else { x }),
        "v_cvt_f32_u32" => return f32_out(int(x.into())),
        "v_cvt_f32_i32" => return f32_out(int(i.into())),
        "v_cvt_f32_f16" => return f32_out(half(a)),
        "v_cvt_f16_f32" => return Ok((Out::Float(single(a), F16), false)),
        "v_cvt_f32_f64" => return f32_out(value(a, F64, rules(mode, F64).1)),
        "v_cvt_u32_f32" => return plain(to_int(single(a), false, 0, u32::MAX.into()) as u32),
        "v_cvt_i32_f32" => return plain(to_int(single(a), false, i32::MIN.into(), i32::MAX.into()) as u32),
        // (a NaN to the end its sign names, not to 0 as the plain conversion has it: the chip)
        "v_cvt_flr_i32_f32" | "v_cvt_rpi_i32_f32" => {
            let x = match single(a) {
                Num::Nan(n) => Num::Inf(n.neg),
                x if name == "v_cvt_rpi_i32_f32" => add(x, num::scale(int(1), -1), 0),
                x => x,
            };
            return plain(to_int(x, true, i32::MIN.into(), i32::MAX.into()) as u32);
        }
        "v_cvt_i16_f16" => return plain(to_int(half(a), false, i16::MIN.into(), i16::MAX.into()) as u32 & 0xffff),
        "v_cvt_u16_f16" => return plain(to_int(half(a), false, 0, u16::MAX.into()) as u32),
        "v_cvt_f16_i16" => return Ok((Out::Float(int((x as i16).into()), F16), false)),
        "v_cvt_f16_u16" => return Ok((Out::Float(int((x as u16).into()), F16), false)),
        // (a signed nibble in sixteenths)
        "v_cvt_off_f32_i4" => return f32_out(num::scale(int((i << 28 >> 28).into()), -4)),
        "v_cvt_norm_i16_f16" | "v_cvt_norm_u16_f16" => return plain(normal(half(a), name.contains("_i16"))),
        "v_cvt_pknorm_i16_f32" | "v_cvt_pknorm_u16_f32" => {
            let n = |v| normal(single(v), name.contains("_i16"));
            return plain(n(a) | n(b) << 16);
        }
        "v_cvt_pknorm_i16_f16" | "v_cvt_pknorm_u16_f16" => {
            let n = |v| normal(half(v), name.contains("_i16"));
            return plain(n(a) | n(b) << 16);
        }
        "v_cvt_pk_u16_u32" => return bits(x.min(0xffff) | y.min(0xffff) << 16),
        "v_cvt_pk_i16_i32" => {
            let held = |v: i32| v.clamp(i16::MIN.into(), i16::MAX.into()) as u32 & 0xffff;
            return bits(held(i) | held(j) << 16);
        }
        "v_cvt_f64_f32" => return Ok((Out::Float(single(a), F64), false)),
        "v_cvt_f64_i32" => return Ok((Out::Float(int(i.into()), F64), false)),
        "v_cvt_f64_u32" => return Ok((Out::Float(int(x.into()), F64), false)),
        "v_cvt_i32_f64" => return plain(to_int(double_of(a), false, i32::MIN.into(), i32::MAX.into()) as u32),
        "v_cvt_u32_f64" => return plain(to_int(double_of(a), false, 0, u32::MAX.into()) as u32),
        "v_frexp_exp_i32_f32" => return plain(parts(single(a)).1 as u32),
        "v_frexp_exp_i16_f16" => return plain(parts(half(a)).1 as u32 & 0xffff),
        "v_frexp_exp_i32_f64" => return plain(parts(double_of(a)).1 as u32),
        // (the bits passed on: only the sign changes)
        "v_cubesc_f32" | "v_cubetc_f32" => {
            // (the face is chosen among the flushed operands, the coordinate passed on as it is: the chip)
            let at = |flush| s.map(|v| value(v & 0xffff_ffff, F32, flush));
            let r = cube(&name[2..8], at(rules(mode, F32).1), at(false));
            return Ok((Out::Kept(r, F32), false));
        }
        "v_cvt_pkrtz_f16_f32" => {
            let h = |v| round(single(v), F16, 3, rules(mode, F16).2) as u32;
            return bits(h(a) | h(b) << 16);
        }
        "v_cvt_pk_u8_f32" => {
            // (the guide is silent on both: Mesa's README-ISA.md says that it rounds as MODE has it for 32-bit
            // floats and stops at 0 and 255)
            let how = [Whole::Even, Whole::Ceil, Whole::Floor, Whole::Trunc][usize::from(rules(mode, F32).0)];
            let at = 8 * (y & 3);
            let byte = to_int(integral(single(a), how), false, 0, 255) as u32;
            return bits(z & !(255 << at) | byte << at);
        }
        // (denormal halves as MODE has them for operands)
        "v_pack_b32_f16" => return Ok((Out::Halves([half(a), half(b)]), false)),
        n if n.starts_with("v_cvt_f32_ubyte") => {
            let at = 8 * n[15..].parse::<u32>().map_err(|e| e.to_string())?;
            return f32_out(int((x >> at & 255).into()));
        }
        "v_ldexp_f32" => return f32_out(num::scale(single(a), j)),
        "v_ldexp_f16" => return Ok((Out::Float(num::scale(half(a), (y as i16).into()), F16), false)),
        "v_ldexp_f64" => return Ok((Out::Float(num::scale(double_of(a), j), F64), false)),
        "v_lshlrev_b64" => return Ok((Out::Bits(b << (a & 63)), false)),
        "v_lshrrev_b64" => return Ok((Out::Bits(b >> (a & 63)), false)),
        "v_ashrrev_i64" => return Ok((Out::Bits(((b as i64) >> (a & 63)) as u64), false)),
        "v_add_co_u32" => return Ok((Out::Whole(a as i128 + b as i128, 32, false), a + b > u32::MAX.into())),
        "v_sub_co_u32" => return Ok((Out::Whole(a as i128 - b as i128, 32, false), b > a)),
        "v_subrev_co_u32" => return Ok((Out::Whole(b as i128 - a as i128, 32, false), a > b)),
        "v_add_co_ci_u32" => {
            return Ok((Out::Whole(a as i128 + b as i128 + c as i128, 32, false), a + b + c > u32::MAX.into()));
        }
        "v_sub_co_ci_u32" => return Ok((Out::Whole(a as i128 - b as i128 - c as i128, 32, false), b + c > a)),
        "v_subrev_co_ci_u32" => return Ok((Out::Whole(b as i128 - a as i128 - c as i128, 32, false), a + c > b)),
        "v_mad_u64_u32" => {
            let r = i128::from(a) * i128::from(b) + i128::from(c);
            return Ok((Out::Whole(r, 64, false), r >> 64 != 0));
        }
        "v_mad_i64_i32" => {
            // (the carry is the sum's true sign, bit 64)
            let r = i128::from(i) * i128::from(j) + i128::from(c as i64);
            return Ok((Out::Whole(r, 64, true), r < 0));
        }
        "v_qsad_pk_u16_u8" | "v_mqsad_pk_u16_u8" => {
            // (four sums, each a byte further into the first source, each in 16 bits)
            let sum = |n: u32| bytes_apart((a >> (8 * n)) as u32, y, name.contains("mqsad")) + (c >> (16 * n) & 0xffff) as u32;
            return Ok((Out::Bits((0..4).fold(0, |r, n| r | u64::from(sum(n) & 0xffff) << (16 * n))), false));
        }
        "v_div_scale_f32" | "v_div_scale_f64" => {
            let f = if name.ends_with("_f64") { F64 } else { F32 };
            let (r, scaled) = div_scale(s.map(|v| if f == F64 { v } else { v & 0xffff_ffff }), f, rules(mode, f).1);
            return Ok((Out::Float(r, f), scaled));
        }
        // (its operands' denormals are kept whatever MODE says, so are the next one's)
        "v_div_fmas_f32" => {
            let r = float_op(m, mode, name, F32, s.map(|v| value(v & 0xffff_ffff, F32, false)), single(acc))?;
            return f32_out(r);
        }
        "v_div_fixup_f32" => {
            // (the quotient as it is, the other two as MODE has operands)
            let r = float_op(m, mode, name, F32, [value(a & 0xffff_ffff, F32, false), single(b), single(c)], int(0))?;
            return Ok((Out::Kept(r, F32), false));
        }
        "v_div_fixup_f16" | "v_div_fixup_f64" => {
            let f = if name.ends_with("f16") { F16 } else { F64 };
            let flush = rules(mode, f).1;
            let r = float_op(m, mode, name, f, [value(a, f, false), value(b, f, flush), value(c, f, flush)], int(0))?;
            return Ok((Out::Kept(r, f), false));
        }
        // (one of the operands, as it was read)
        n if ["v_min", "v_max", "v_med3"].iter().any(|p| n.starts_with(p)) && ["_f16", "_f32", "_f64"].iter().any(|t| n.ends_with(t)) => {
            let f = if n.ends_with("f16") { F16 } else if n.ends_with("f32") { F32 } else { F64 };
            let v = match f {
                F16 => s.map(half),
                F32 => s.map(single),
                _ => s.map(double_of),
            };
            return Ok((Out::Kept(float_op(m, mode, name, f, v, int(0))?, f), false));
        }
        "v_trig_preop_f64" => return Ok((Out::Float(table::preop(a, y), F64), false)),
        // (the unit for roots, logarithms and turns)
        "v_rcp_f64" | "v_rsq_f64" | "v_sqrt_f64" => return Ok((Out::Table(table(&name[2..name.len() - 4], double_of(a), F64), F64), false)),
        "v_rcp_f32" | "v_rcp_iflag_f32" | "v_rsq_f32" | "v_sqrt_f32" | "v_exp_f32" | "v_log_f32" | "v_sin_f32" | "v_cos_f32" => {
            let y = table(&name[2..name.len() - 4], value(a & 0xffff_ffff, F32, true), F32);
            return Ok((Out::Table(y, F32), false));
        }
        "v_rcp_f16" | "v_rsq_f16" | "v_sqrt_f16" | "v_exp_f16" | "v_log_f16" | "v_sin_f16" | "v_cos_f16" => {
            let y = table(&name[2..name.len() - 4], half(a), F16);
            return Ok((Out::Table(y, F16), false));
        }
        "v_dot2c_f32_f16" => return f32_out(dot2(a, b, single(acc), rules(mode, F16).1)),
        _ => {}
    }
    if let Some((r, n, signed)) = held(name, [x, y, if name.starts_with("v_dot4c") { acc as u32 } else { z }]) {
        return Ok((Out::Whole(r, n, signed), false));
    }
    if name.ends_with("_f32") {
        let r = float_op(m, mode, name, F32, s.map(single), single(acc))?;
        return f32_out(r);
    }
    if name.ends_with("_f16") {
        let r = float_op(m, mode, name, F16, s.map(half), half(acc))?;
        return Ok((Out::Float(r, F16), false));
    }
    if name.ends_with("_f64") {
        let r = float_op(m, mode, name, F64, s.map(double_of), double_of(acc))?;
        return Ok((Out::Float(r, F64), false));
    }
    let low24 = |v: i32| v << 8 >> 8;
    // The lanes under this one, as a mask.
    let below = (1u64 << lane) - 1;
    bits(match name {
        "v_and_b32" => x & y,
        "v_or_b32" => x | y,
        "v_xor_b32" => x ^ y,
        "v_xnor_b32" => !(x ^ y),
        "v_not_b32" => !x,
        "v_bfrev_b32" => x.reverse_bits(),
        "v_ffbh_u32" => if x == 0 { u32::MAX } else { x.leading_zeros() },
        "v_ffbl_b32" => if x == 0 { u32::MAX } else { x.trailing_zeros() },
        "v_ffbh_i32" => match (x ^ (i >> 31) as u32).leading_zeros() {
            32 => u32::MAX,
            n => n,
        },
        "v_lshlrev_b32" => y << (x & 31),
        "v_lshrrev_b32" => y >> (x & 31),
        "v_ashrrev_i32" => (j >> (x & 31)) as u32,
        "v_min_i32" => i.min(j) as u32,
        "v_max_i32" => i.max(j) as u32,
        "v_min_u32" => x.min(y),
        "v_max_u32" => x.max(y),
        "v_min3_i32" => i.min(j).min(k) as u32,
        "v_max3_i32" => i.max(j).max(k) as u32,
        "v_med3_i32" => i.max(j).min(i.min(j).max(k)) as u32,
        "v_min3_u32" => x.min(y).min(z),
        "v_max3_u32" => x.max(y).max(z),
        "v_med3_u32" => x.max(y).min(x.min(y).max(z)),
        "v_mul_hi_u32_u24" => (u64::from(x & 0xff_ffff) * u64::from(y & 0xff_ffff) >> 32) as u32,
        "v_lerp_u8" => {
            let at = |v: u32, n: u32| v >> (8 * n) & 255;
            (0..4).fold(0, |r, n| r | ((at(x, n) + at(y, n) + (at(z, n) & 1)) >> 1) << (8 * n))
        }
        "v_sat_pk_u8_i16" => {
            let byte = |v: u32| (v as i16).clamp(0, 255) as u32;
            byte(x) | byte(x >> 16) << 8
        }
        "v_mul_hi_i32_i24" => (i64::from(low24(i)) * i64::from(low24(j)) >> 32) as u32,
        "v_mul_lo_u32" | "v_mul_lo_i32" => x.wrapping_mul(y),
        "v_mul_hi_u32" => (a * b >> 32) as u32,
        "v_mul_hi_i32" => (i64::from(i) * i64::from(j) >> 32) as u32,
        "v_bfe_u32" => x >> (y & 31) & ((1 << (z & 31)) - 1),
        "v_bfe_i32" => {
            // (by the field's own sign: the guide's formula shows no extension, its types do. A
            // field past bit 31 ends there: LLVM folds the instruction so for this hardware)
            let (at, n) = (y & 31, z & 31);
            match n {
                0 => 0,
                n if at + n < 32 => (i << (32 - at - n) >> (32 - n)) as u32,
                _ => (i >> at) as u32,
            }
        }
        "v_bfi_b32" => x & y | !x & z,
        "v_bfm_b32" => ((1 << (x & 31)) - 1) << (y & 31),
        "v_alignbit_b32" => ((a << 32 | b) >> (c & 31)) as u32,
        "v_alignbyte_b32" => ((a << 32 | b) >> (8 * (c & 3))) as u32,
        "v_bcnt_u32_b32" => x.count_ones().wrapping_add(y),
        "v_mbcnt_lo_u32_b32" => (x & below as u32).count_ones().wrapping_add(y),
        "v_mbcnt_hi_u32_b32" => (x & (below >> 32) as u32).count_ones().wrapping_add(y),
        "v_lshl_add_u32" => (x << (y & 31)).wrapping_add(z),
        "v_add_lshl_u32" => x.wrapping_add(y) << (z & 31),
        "v_lshl_or_b32" => x << (y & 31) | z,
        "v_and_or_b32" => x & y | z,
        "v_or3_b32" => x | y | z,
        "v_xor3_b32" => x ^ y ^ z,
        "v_xad_u32" => (x ^ y).wrapping_add(z),
        "v_add3_u32" => x.wrapping_add(y).wrapping_add(z),
        "v_perm_b32" => {
            let bytes = (a << 32 | b).to_le_bytes();
            let sign = |n: usize| if bytes[n] >> 7 == 1 { 255 } else { 0 };
            u32::from_le_bytes(z.to_le_bytes().map(|sel| match sel {
                0..=7 => bytes[usize::from(sel)],
                8..=11 => sign(2 * usize::from(sel - 8) + 1),
                12 => 0,
                _ => 255,
            }))
        }
        "v_lshlrev_b16" => (y & 0xffff) << (x & 15) & 0xffff,
        "v_lshrrev_b16" => (y & 0xffff) >> (x & 15),
        "v_ashrrev_i16" => (i32::from(y as i16) >> (x & 15)) as u32 & 0xffff,
        "v_mul_lo_u16" => x.wrapping_mul(y) & 0xffff,
        "v_max_u16" => x.max(y),
        "v_min_u16" => x.min(y),
        "v_max_i16" => (x as i16).max(y as i16) as u16 as u32,
        "v_min_i16" => (x as i16).min(y as i16) as u16 as u32,
        "v_max3_u16" => x.max(y).max(z),
        "v_min3_u16" => x.min(y).min(z),
        "v_med3_u16" => x.max(y).min(x.min(y).max(z)),
        "v_max3_i16" => (x as i16).max(y as i16).max(z as i16) as u16 as u32,
        "v_min3_i16" => (x as i16).min(y as i16).min(z as i16) as u16 as u32,
        "v_med3_i16" => {
            let [x, y, z] = [x, y, z].map(|v| v as i16);
            x.max(y).min(x.min(y).max(z)) as u16 as u32
        }
        _ => return Err("not in the reference".to_owned()),
    })
}

/// The whole-number operations that take the clamp: the exact result, its bits, and whether it has
/// a sign.
fn held(name: &str, [x, y, z]: [u32; 3]) -> Option<(i128, u32, bool)> {
    let sum = |n: u32, signed: bool| -> i128 {
        (0..32 / n).map(|k| [x, y].map(|v| if signed { i128::from((v << (32 - n - n * k)) as i32 >> (32 - n)) } else { i128::from(v >> (n * k) & ((1 << n) - 1)) })).map(|[a, b]| a * b).sum()
    };
    let u = [x, y, z].map(i128::from);
    let i = [x, y, z].map(|v| i128::from(v as i32));
    let h = [x, y, z].map(|v| i128::from(v as u16));
    let g = [x, y, z].map(|v| i128::from(v as i16));
    let t = [x, y].map(|v| i128::from(v & 0xff_ffff));
    let s = [x, y].map(|v| i128::from((v as i32) << 8 >> 8));
    Some(match name {
        "v_add_nc_u32" => (u[0] + u[1], 32, false),
        "v_sub_nc_u32" => (u[0] - u[1], 32, false),
        "v_subrev_nc_u32" => (u[1] - u[0], 32, false),
        "v_add_nc_i32" => (i[0] + i[1], 32, true),
        "v_sub_nc_i32" => (i[0] - i[1], 32, true),
        "v_add_nc_u16" => (h[0] + h[1], 16, false),
        "v_sub_nc_u16" => (h[0] - h[1], 16, false),
        "v_add_nc_i16" => (g[0] + g[1], 16, true),
        "v_sub_nc_i16" => (g[0] - g[1], 16, true),
        "v_mad_u16" => (h[0] * h[1] + h[2], 16, false),
        "v_mad_i16" => (g[0] * g[1] + g[2], 16, true),
        "v_mad_u32_u16" => (h[0] * h[1] + u[2], 32, false),
        "v_mad_i32_i16" => (g[0] * g[1] + i[2], 32, true),
        "v_mad_u32_u24" => (t[0] * t[1] + u[2], 32, false),
        "v_mad_i32_i24" => (s[0] * s[1] + i[2], 32, true),
        "v_mul_u32_u24" => (t[0] * t[1], 32, false),
        "v_mul_i32_i24" => (s[0] * s[1], 32, true),
        "v_dot2_i32_i16" => (sum(16, true) + i[2], 32, true),
        "v_dot2_u32_u16" => (sum(16, false) + u[2], 32, false),
        "v_dot4_i32_i8" | "v_dot4c_i32_i8" => (sum(8, true) + i[2], 32, true),
        "v_dot4_u32_u8" => (sum(8, false) + u[2], 32, false),
        "v_dot8_i32_i4" => (sum(4, true) + i[2], 32, true),
        "v_dot8_u32_u4" => (sum(4, false) + u[2], 32, false),
        "v_sad_u32" => ((u[0] - u[1]).abs() + u[2], 32, false),
        "v_sad_u16" => ((h[0] - h[1]).abs() + i128::from((x >> 16).abs_diff(y >> 16)) + u[2], 32, false),
        "v_sad_u8" | "v_msad_u8" => (i128::from(bytes_apart(x, y, name == "v_msad_u8")) + u[2], 32, false),
        "v_sad_hi_u8" => ((i128::from(bytes_apart(x, y, false)) << 16) + u[2], 32, false),
        _ => return None,
    })
}

/// The sum of the four bytes' distances; `masked`: without those whose second byte is 0.
fn bytes_apart(x: u32, y: u32, masked: bool) -> u32 {
    let pairs = x.to_le_bytes().into_iter().zip(y.to_le_bytes());
    pairs.filter(|p| !masked || p.1 != 0).map(|(x, y)| u32::from(x.abs_diff(y))).sum()
}

/// A float as 16 normalised bits: the nearest, ties to even; 0 for a NaN.
fn normal(x: Num, signed: bool) -> u32 {
    let top = if signed { 0x7fff } else { 0xffff };
    to_int(integral(mul(x, int(top)), Whole::Even), false, if signed { -top } else { 0 }, top) as u32 & 0xffff
}

/// `x` as a mantissa of at least a half and under 1, and its exponent; what has none (0, infinite,
/// no number) as it is, with 0.
fn parts(x: Num) -> (Num, i32) {
    match x {
        Num::Fin { m, e, .. } if m != 0 => {
            let n = 128 - m.leading_zeros() as i32 + e;
            (num::scale(x, -n), n)
        }
        x => (x, 0),
    }
}

/// The operations on singles, halves and doubles.
fn float_op(_m: &mut Machine, mode: u32, name: &str, f: Fmt, v: [Num; 3], acc: Num) -> R<Num> {
    let (r, flush_in, flush) = rules(mode, f);
    let [a, b, c] = v;
    let zero = |x: Num| matches!(x, Num::Fin { m: 0, .. });
    // A multiply of its own: rounded, then read again.
    let rounded = |x: Num| value(round(x, f, r, flush), f, flush_in);
    // (DX9: zero times anything is zero, +0)
    let legacy = || if zero(a) || zero(b) { int(0) } else { mul(a, b) };
    let stem = name.trim_start_matches("v_").trim_end_matches("_f32").trim_end_matches("_f16").trim_end_matches("_f64");
    Ok(match stem {
        "add" => add(a, b, r),
        "sub" => add(a, neg(b), r),
        "subrev" => add(neg(a), b, r),
        "mul" => mul(a, b),
        "mul_legacy" => legacy(),
        // (`num::fma_twice`: the device's `FMad` that rounds the product, singles alone)
        "fma" | "fmaak" | "fmamk" if num::twice() && f == num::F32 => add(rounded(mul(a, b)), c, r),
        "fmac" if num::twice() && f == num::F32 => add(rounded(mul(a, b)), acc, r),
        "fma" | "fmaak" | "fmamk" => add(mul(a, b), c, r),
        "fmac" => add(mul(a, b), acc, r),
        "mad" | "madak" | "madmk" => add(rounded(mul(a, b)), c, r),
        "mac" => add(rounded(mul(a, b)), acc, r),
        "mad_legacy" => add(rounded(legacy()), c, r),
        "mac_legacy" => add(rounded(legacy()), acc, r),
        "min" => pick(a, b, false),
        "max" => pick(a, b, true),
        "min3" => pick(pick(a, b, false), c, false),
        "max3" => pick(pick(a, b, true), c, true),
        "med3" => {
            if v.iter().any(|x| matches!(x, Num::Nan(_))) {
                return Ok(pick(pick(a, b, false), c, false));
            }
            // (-0 is under +0 here too)
            let top = pick(pick(a, b, true), c, true);
            let below0 = |x: Num| matches!(x, Num::Fin { neg: true, m: 0, .. });
            let is = |x: Num| num::cmp(top, x) == std::cmp::Ordering::Equal && below0(top) == below0(x);
            if is(a) {
                pick(b, c, true)
            } else if is(b) {
                pick(a, c, true)
            } else {
                pick(a, b, true)
            }
        }
        "floor" => integral(a, Whole::Floor),
        "ceil" => integral(a, Whole::Ceil),
        "trunc" => integral(a, Whole::Trunc),
        "rndne" => integral(a, Whole::Even),
        "fract" => match a {
            Num::Inf(_) => num::MADE,
            Num::Nan(_) => a,
            // (never 1: LLVM takes `min(x - floor(x), the greatest under 1)` as this
            // instruction on this hardware)
            // (a whole number gives +0 in every round mode)
            a => match value(round(add(a, neg(integral(a, Whole::Floor)), 0), f, r, flush), f, false) {
                x if num::cmp(x, int(1)) != std::cmp::Ordering::Less => value(f.one() - 1, f, false),
                x => x,
            },
        },
        "cubeid" | "cubema" => cube(stem, v, v),
        "frexp_mant" => parts(a).0,
        "div_fixup" => div_fixup(a, b, c, f),
        // (undoes what the scaling did, which way by the third source's exponent: the chip. The
        // guide says 2^32, and 2^64 for doubles)
        "div_fmas" => {
            let r = add(mul(a, b), c, r);
            let up = if f == F64 { 128 } else { 64 };
            let large = match c {
                Num::Fin { m, .. } => m != 0 && parts(c).1 > 1,
                _ => true,
            };
            if zero(acc) { r } else { num::scale(r, if large { up } else { -up }) }
        }
        // (a light's power: the product, unless the third is no positive number or the second the
        // least one there is)
        "mullit" => {
            let least = matches!(b, Num::Nan(_) | Num::Inf(true)) || round(b, f, 0, false) == f.sign() | (f.inf() - 1);
            let none = matches!(c, Num::Nan(_)) || num::cmp(c, int(0)) != std::cmp::Ordering::Greater;
            if least || none { value(f.sign() | (f.inf() - 1), f, false) } else { legacy() }
        }
        _ => return Err("not in the reference".to_owned()),
    })
}

/// One of the functions the hardware has tables for.
fn table(stem: &str, a: Num, f: Fmt) -> Num {
    use table::Root;
    let root = match stem {
        "rcp" | "rcp_iflag" => Some(Root::Rcp),
        "rsq" => Some(Root::Rsq),
        "sqrt" => Some(Root::Sqrt),
        _ => None,
    };
    let turns = matches!(stem, "sin" | "cos");
    let y = match a {
        Num::Fin { neg, m, e } if m != 0 => {
            if neg && matches!(stem, "rsq" | "sqrt" | "log") {
                return num::MADE;
            }
            match (root, stem) {
                // (a half's is the true value rounded once, but for the turns)
                _ if f == F16 && !turns => inexact(stem, a),
                (Some(op), _) if f == F64 => return table::root64(op, neg, m, e),
                (Some(op), _) => table::root32(op, neg, m, e),
                (_, "exp") => table::exp32(neg, m, e),
                (_, "log") => table::log32(m, e),
                _ => match table::turn(stem == "cos", neg, m, e) {
                    (y, true) if f == F32 => table::cut(y),
                    (y, _) => y,
                },
            }
        }
        _ => return inexact(stem, a),
    };
    moved(y, turns || stem == "log")
}

/// The first step of a division: `s0` (the divisor `b` or the dividend `c`) scaled so that the steps
/// after it neither overflow nor lose bits, and whether [`float_op`]'s `div_fmas` must undo it. It
/// looks at the exponent fields alone. The guide's table is the same but for two lines of it,
/// taken from the chip over all pairs of 32 exponents: the flag also stands for a quotient too small
/// and a divisor under 2^126, and the divisor is scaled down there even with the flag.
fn div_scale(bits: [u64; 3], f: Fmt, flush: bool) -> (Num, bool) {
    let (far, up, low) = if f == F64 { (768, 128, 53) } else { (96, 64, 24) };
    let top = f.inf() >> (f.p - 1);
    let exp = |x: u64| (x >> (f.p - 1) & top) as i64;
    let [s0, b, c] = bits;
    let x = value(s0, f, flush);
    let zero = |x: u64| matches!(value(x, f, flush), Num::Fin { m: 0, .. });
    let apart = exp(c) - exp(b);
    let flag = apart.abs() >= far;
    let by = if zero(b) || zero(c) {
        return (num::MADE, flag);
    } else if apart >= far {
        if s0 == b { up } else { 0 }
    } else if exp(b) == 0 {
        up
    } else if exp(b) >= top as i64 - 2 {
        if flag && s0 != b { 0 } else { -up }
    } else if flag {
        if s0 == b { 0 } else { up }
    } else if exp(c) <= low {
        up
    } else {
        0
    };
    // (scaled down far under the least normal number it wraps to an infinity, a double from 11 to 14 places
    // under it on; only a value that is neither the divisor nor the dividend comes there, and the guide wants
    // one of the two)
    if by < 0 && exp(s0) < if f == F64 { 117 } else { 64 } && !matches!(x, Num::Fin { m: 0, .. } | Num::Nan(_)) {
        return (Num::Inf(s0 & f.sign() != 0), flag);
    }
    (num::scale(x, by), flag)
}

/// Two products of halves and a single, rounded once. A NaN among them is made quiet, and goes before
/// one that a product or the sum makes.
fn dot2(a: u64, b: u64, c: Num, flush: bool) -> Num {
    let h = |v: u64, n: u32| value(v >> (16 * n) & 0xffff, F16, flush);
    let v = [h(a, 0), h(b, 0), h(a, 1), h(b, 1), c].map(|x| match x {
        Num::Nan(p) => Num::Nan(num::Payload { frac: p.frac | 1 << 51, ..p }),
        x => x,
    });
    if let Some(&nan) = v.iter().find(|x| matches!(x, Num::Nan(_))) {
        return nan;
    }
    // (the sum of two such products is exact; without its low zeros it is of 80 bits at most)
    let sum = match add(mul(v[0], v[1]), mul(v[2], v[3]), 0) {
        Num::Fin { neg, m, e } if m != 0 => Num::Fin { neg, m: m >> m.trailing_zeros(), e: e + m.trailing_zeros() as i32 },
        x => x,
    };
    add(sum, c, 0)
}

/// `y`, the true value of one of [`inexact`]'s functions, moved by [`num::nudge`] times a last place
/// of a 32-bit float: its own, or (`of_one`, for functions that pass through 0) that of 1 at least.
fn moved(y: Num, of_one: bool) -> Num {
    let (Num::Fin { neg, m, e }, n) = (y, num::nudge()) else { return y };
    if n == 0.0 {
        return y;
    }
    let v = m as f64 * 2f64.powi(e) * if neg { -1.0 } else { 1.0 };
    let size = if of_one { v.abs().max(1.0) } else { v.abs() };
    value((v + n * size * 2f64.powi(-23)).to_bits(), F64, false)
}

/// The same functions by doubles: for a half, which is the true value rounded once, and for what is no
/// number, endless or 0.
fn inexact(stem: &str, a: Num) -> Num {
    let x = match a {
        Num::Nan(_) => return a,
        Num::Inf(n) => if n { f64::NEG_INFINITY } else { f64::INFINITY },
        Num::Fin { neg, m, e } => {
            let v = m as f64 * 2f64.powi(e);
            if neg { -v } else { v }
        }
    };
    let y = match stem {
        "rcp" | "rcp_iflag" => 1.0 / x,
        "rsq" => 1.0 / if x == 0.0 { x } else { x.sqrt() },
        "sqrt" => x.sqrt(),
        "exp" => x.exp2(),
        "log" => x.log2(),
        "cos" if x == 0.0 => 1.0,
        _ if x == 0.0 => x,
        _ => return num::MADE,
    };
    // (the sign of what is no number would be this processor's: x86 makes it minus as the chip does, ARM plus. Found by Gear on an M5 Max.)
    if y.is_nan() { num::MADE } else { value(y.to_bits(), F64, false) }
}

/// The last step of a division: the quotient `q` of `c` by `b`, or what the special cases give.
fn div_fixup(q: Num, b: Num, c: Num, f: Fmt) -> Num {
    let sign = |x: Num| match x {
        Num::Nan(n) => n.neg,
        Num::Inf(n) => n,
        Num::Fin { neg, .. } => neg,
    };
    let zero = |x: Num| matches!(x, Num::Fin { m: 0, .. });
    let endless = |x: Num| matches!(x, Num::Inf(_));
    let neg_out = sign(b) != sign(c);
    match (b, c) {
        (_, Num::Nan(_)) => c,
        (Num::Nan(_), _) => b,
        _ if zero(b) && zero(c) || endless(b) && endless(c) => num::MADE,
        _ if zero(b) || endless(c) => Num::Inf(neg_out),
        _ if endless(b) || zero(c) => Num::Fin { neg: neg_out, m: 0, e: 0 },
        // (by the exponent fields; a half has no such test)
        _ if f != F16 && field(c, f) - field(b, f) < f.emin - f.p as i32 => Num::Fin { neg: neg_out, m: 0, e: 0 },
        _ if matches!(q, Num::Nan(_)) => Num::Inf(neg_out),
        _ => if sign(q) == neg_out { q } else { neg(q) },
    }
}

/// The exponent field of `x` in `f`.
fn field(x: Num, f: Fmt) -> i32 {
    match x {
        Num::Fin { m: 0, .. } => 0,
        Num::Fin { .. } => (parts(x).1 - 1 + f.emax).max(0),
        _ => 2 * f.emax + 1,
    }
}

/// The cube map's face, coordinates and major axis (by the guide's tables).
fn cube(what: &str, [x, y, z]: [Num; 3], kept: [Num; 3]) -> Num {
    use std::cmp::Ordering::Less;
    let size = |a: Num| match a {
        Num::Inf(_) => Num::Inf(false),
        Num::Fin { m, e, .. } => Num::Fin { neg: false, m, e },
        Num::Nan(_) => a,
    };
    let nan = |a: Num| matches!(a, Num::Nan(_));
    // (a test with a NaN fails)
    let ge = |a: Num, b: Num| !nan(a) && !nan(b) && num::cmp(size(a), size(b)) != Less;
    let below = |a: Num| !nan(a) && num::cmp(a, int(0)) == Less;
    let flip = |a: Num, yes: bool| if yes { neg(a) } else { a };
    let (major, face) = if ge(z, x) && ge(z, y) {
        (z, 4)
    } else if ge(y, x) {
        (y, 2)
    } else {
        (x, 0)
    };
    let under = below(major);
    let [x, y, z] = kept;
    match (what, face) {
        ("cubeid", _) => int(face + i64::from(under)),
        // (doubled as an output modifier does it: -0 to +0)
        ("cubema", _) => if matches!(major, Num::Fin { m: 0, .. }) { int(0) } else { num::scale(major, 1) },
        ("cubesc", 4) => flip(x, under),
        ("cubesc", 2) => x,
        ("cubesc", _) => flip(z, !under),
        (_, 2) => flip(z, under),
        _ => neg(y),
    }
}

/// VOP3P: two halves at once, or one multiply-add of mixed operands.
fn packed_op(m: &mut Machine, mode: u32, name: &str, v: &Valu, s: [u64; 3], acc: u32) -> R<u64> {
    if let Some(tail) = name.strip_prefix("v_fma_mix") {
        let mut x = [num::MADE; 3];
        for (i, x) in x.iter_mut().enumerate() {
            let f = if v.opsel_hi >> i & 1 == 1 { F16 } else { F32 };
            let mut b = s[i];
            if f == F16 {
                // (the low half is the constant as a half, the high one zero: the chip)
                if let Operand::Const(c @ 240..=248) = v.src[i] {
                    const HALVES: [u64; 9] = [0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118];
                    b = HALVES[c as usize - 240];
                }
                b = b >> (16 * (v.opsel >> i & 1)) & 0xffff;
            }
            // (`neg_hi` is the absolute value here)
            b = if v.neg_hi >> i & 1 == 1 { b & !f.sign() } else { b };
            b = if v.neg >> i & 1 == 1 { b ^ f.sign() } else { b };
            *x = value(b, f, rules(mode, f).1);
            // (an operand is a single by then, so a NaN that ends as a half is made quiet)
            if let Num::Nan(n) = x {
                n.p = F32.p;
            }
        }
        let f = if tail == "_f32" { F32 } else { F16 };
        let r = finish(mode, add(mul(x[0], x[1]), x[2], rules(mode, f).0), f, 0, v.clamp);
        return Ok(match tail {
            "_f32" => r,
            "lo_f16" => u64::from(acc & 0xffff_0000) | r,
            _ => u64::from(acc & 0xffff) | r << 16,
        });
    }
    if name.starts_with("v_dot") {
        let mut x = [s[0], s[1]];
        // (the halves' selects, also for bytes and nibbles)
        let signs = if name == "v_dot2_f32_f16" { [v.neg, v.neg_hi] } else { [0; 2] };
        for (i, x) in x.iter_mut().enumerate() {
            let half = |sel: u8, sign: u8| (*x >> (16 * (sel >> i & 1)) & 0xffff) ^ if sign >> i & 1 == 1 { 0x8000 } else { 0 };
            *x = half(v.opsel, signs[0]) | half(v.opsel_hi, signs[1]) << 16;
        }
        if name == "v_dot2_f32_f16" {
            // (the clamp does nothing here)
            // (the third one's high sign is the absolute value, as in a mixed multiply-add)
            let c = if v.neg_hi >> 2 & 1 == 1 { s[2] & (F32.sign() - 1) } else { s[2] };
            let c = value(if v.neg >> 2 & 1 == 1 { c ^ F32.sign() } else { c }, F32, rules(mode, F32).1);
            let r = dot2(x[0], x[1], c, rules(mode, F16).1);
            return Ok(finish(mode, r, F32, 0, false));
        }
        let (r, n, signed) = held(name, [x[0] as u32, x[1] as u32, s[2] as u32]).ok_or("not in the reference")?;
        return Ok(whole(r, n, signed, v.clamp));
    }
    let ty = types(name)?;
    let one = match name {
        "v_pk_add_i16" | "v_pk_add_u16" | "v_pk_sub_i16" | "v_pk_sub_u16" => format!("v_{}_nc_{}", &name[5..8], &name[9..]),
        _ => format!("v_{}", name.trim_start_matches("v_pk_")),
    };
    let opsel_hi = if name == "v_pk_fmac_f16" { 7 } else { v.opsel_hi };
    let mut r = 0;
    for h in 0..2 {
        let (sel, sign) = if h == 0 { (v.opsel, v.neg) } else { (opsel_hi, v.neg_hi) };
        let mut x = [0; 3];
        for (i, x) in x.iter_mut().enumerate().take(v.src.len()) {
            let mut b = s[i] >> (16 * (sel >> i & 1)) & 0xffff;
            if sign >> i & 1 == 1 {
                let Ty::F(f) = ty[i] else { return Err("a sign on whole halves".to_owned()) };
                b ^= f.sign();
            }
            *x = b;
        }
        let half = match op(m, mode, &one, x, u64::from(acc >> (16 * h) & 0xffff), 0)?.0 {
            Out::Float(y, f) => finish(mode, y, f, 0, v.clamp),
            Out::Kept(y, f) => finished(mode, y, f, 0, v.clamp, 0, false),
            Out::Whole(y, n, signed) => whole(y, n, signed, v.clamp),
            // (the shifts have nothing to hold)
            Out::Bits(_) if v.clamp && !name.contains("sh") => return Err("a clamp of whole halves".to_owned()),
            Out::Bits(y) => y,
            Out::Plain(y) => y.into(),
            Out::Table(..) | Out::Halves(_) => return Err("not in the reference".to_owned()),
        };
        r |= (half & 0xffff) << (16 * h);
    }
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the table unit gives for `bits`, as a program without modifiers gets it (singles flushed, the
    /// others' denormals kept).
    fn answer(name: &str, bits: u64) -> u64 {
        let f = match &name[name.len() - 3..] {
            "f16" => F16,
            "f32" => F32,
            _ => F64,
        };
        round(table(&name[2..name.len() - 4], value(bits, f, f == F32), f), f, 0, f == F32)
    }

    #[test]
    fn the_table_unit_gives_a_chips_bits() {
        // (a gfx1036's answers, at random places)
        const CHIP: &[(&str, &[(u64, u64)])] = &[
            ("v_rcp_f32", &[(0x3f7c8016, 0x3f81c62a), (0x3c1a33ad, 0x42d4802c), (0x4333fa9d, 0x3bb610d4), (0x3d49d2e5, 0x41a25c04), (0x3da99921, 0x414135ab), (0x3d00b611, 0x41fe95e1), (0x3f404bdd, 0x3faa6756), (0x3b435b62, 0x43a7bbe6)]),
            ("v_rcp_iflag_f32", &[(0x380ffa60, 0x46e3971d), (0x38374dec, 0x46b2c345), (0x42bba229, 0x3c2ea36d), (0x43251088, 0x3bc68429), (0x3cf14fe7, 0x4207ca7b), (0x41715b76, 0x3d87c3fa), (0x3bc0c03a, 0x432a0077), (0x4035d669, 0x3eb4346e)]),
            ("v_rsq_f32", &[(0x3c1fe88b, 0x4121f47b), (0x3f7cc8a8, 0x3f80cfcc), (0x3f292534, 0x3f9d7884), (0x3881e3a3, 0x42fe21a7), (0x3aa809c3, 0x41df6e05), (0x3f7db982, 0x3f80929a), (0x3c20face, 0x41216a49), (0x3cfbd949, 0x40b6814f)]),
            ("v_sqrt_f32", &[(0x3f836929, 0x3f81b1b6), (0x3f7fa8bd, 0x3f7fd45b), (0x3f6357b8, 0x3f713f06), (0x3f838934, 0x3f81c185), (0x3f8b5cf0, 0x3f858f8c), (0x3e50dcdd, 0x3ee73bbd), (0x3b67d7ff, 0x3d739f66), (0x3ca994b0, 0x3e1354ab)]),
            ("v_exp_f32", &[(0x4136e124, 0x452c711c), (0x384a0cb1, 0x3f800118), (0x391ae201, 0x3f80035b), (0x3e24b1d2, 0x3f8f1873), (0x3b3d1803, 0x3f80419a), (0x3f7f0aad, 0x3fff562d), (0x3f7fbaa7, 0x3fffcff3), (0x3f77add8, 0x3ffa4bff)]),
            ("v_log_f32", &[(0x4213b667, 0x40a69cdc), (0x3a9431b6, 0xc11c9e55), (0x3d388609, 0xc08f1d66), (0x3f819685, 0x3c91b80a), (0x386a9422, 0xc1620465), (0x40add12e, 0x401c4054), (0x3de1ab1b, 0xc04ba4e6), (0x42592f80, 0x40b868ba)]),
            ("v_sin_f32", &[(0x3fc15087, 0xbd840fee), (0x4296ab50, 0x3f5cae5b), (0x40109cbf, 0x3f7f89a1), (0x3eceb359, 0x3f119a1e), (0x3f19f9ed, 0xbf186117), (0x3d553d68, 0x3ea481eb), (0x3f80e96c, 0x3d37449c), (0x396ba216, 0x3ab910d6)]),
            ("v_cos_f32", &[(0x3f81eb42, 0x3f7edd75), (0x42ed5949, 0xbeea343a), (0x435f7229, 0xbf715f58), (0x3f8053e6, 0x3f7ff784), (0x427cdbab, 0x3e62650e), (0x3a9ca5cc, 0x3f7ffe26), (0x3ec4e945, 0xbf3f9812), (0x3c3dbeb9, 0x3f7f5292)]),
            ("v_rcp_f16", &[(0x10d4, 0x66a1), (0x638a, 0x143f), (0x3555, 0x4200), (0x2e66, 0x4900)]),
            ("v_rsq_f16", &[(0x10d4, 0x5126), (0x638a, 0x281f), (0x3555, 0x3eee), (0x2e66, 0x4253)]),
            ("v_sqrt_f16", &[(0x10d4, 0x2637), (0x638a, 0x4fc4), (0x3555, 0x389e), (0x2e66, 0x350f)]),
            ("v_exp_f16", &[(0x10d4, 0x3c00), (0x638a, 0x7c00), (0x3555, 0x3d0a), (0x2e66, 0x3c49)]),
            ("v_log_f16", &[(0x10d4, 0xc95d), (0x638a, 0x48f5), (0x3555, 0xbe57), (0x2e66, 0xc2a5)]),
            ("v_sin_f16", &[(0x10d4, 0x1b96), (0x638a, 0x0), (0x3555, 0x3aee), (0x2e66, 0x38b4)]),
            ("v_cos_f16", &[(0x10d4, 0x3c00), (0x638a, 0x3c00), (0x3555, 0xb7fe), (0x2e66, 0x3a79)]),
            ("v_rcp_f64", &[(0x4a7cb11d2f22b2f2, 0x3561d84401300000), (0xe326bc49151fd6f0, 0x9cb685155eb80000), (0xa311eb75eb186d1a, 0xdccc926160c80000), (0x3b09607076a6c37e, 0x44d42d0cb8dc0000)]),
            ("v_rsq_f64", &[(0x4d7d38b308ffdd51, 0x3927adc2d64c0000), (0x2fbb3348fdd18a7, 0x5e685202d2060000), (0x26b67824b7605820, 0x4c8b00d12dcc0000), (0xe875cfa8c85559c, 0x58a2b9ad5fb40000)]),
            ("v_sqrt_f64", &[(0x171a8e634b91a4c9, 0x2b849cf311e80000), (0x4e03faa2eea7027, 0x2266cd7680960000), (0x55ccec142ed9aab4, 0x4ade6c14e0540000), (0x6db4b0ca7b9fc4ec, 0x56d231dc0aaa0000)]),
        ];
        for (name, pairs) in CHIP {
            for &(x, want) in *pairs {
                let got = answer(name, x);
                assert_eq!(got, want, "{name} {x:#x}: {got:#x}, the chip {want:#x}");
            }
        }
    }

    #[test]
    fn no_number_has_the_chips_sign_on_every_processor() {
        for stem in ["log", "rsq", "sqrt"] {
            for (f, less, want) in [("f16", 0xfc00, 0xfe00), ("f32", 0xff80_0000, 0xffc0_0000)] {
                let got = answer(&format!("v_{stem}_{f}"), less);
                assert_eq!(got, want, "v_{stem}_{f} of minus infinity: {got:#x}");
            }
        }
    }

    /// The same over a folder of a chip's answers (MODEL_TABLES): a file a function, `v_rcp_f32.bin`, of
    /// pairs of 64-bit words, input and answer.
    #[test]
    fn the_table_unit_gives_a_chips_bits_everywhere() {
        let Ok(dir) = std::env::var("MODEL_TABLES") else { return };
        let mut wrong = 0;
        for file in std::fs::read_dir(dir).unwrap().flatten() {
            let name = file.file_name().to_string_lossy().trim_end_matches(".bin").to_owned();
            let bytes = std::fs::read(file.path()).unwrap();
            let word = |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap());
            let bad: Vec<_> = bytes
                .chunks_exact(16)
                .map(|p| (word(&p[..8]), word(&p[8..])))
                .filter(|&(x, want)| answer(&name, x) != want)
                .map(|(x, want)| format!("{x:#x}: {:#x}, the chip {want:#x}", answer(&name, x)))
                .collect();
            println!("TABLE {name}: {} of {} differ {:?}", bad.len(), bytes.len() / 16, &bad[..bad.len().min(4)]);
            wrong += bad.len();
        }
        assert_eq!(wrong, 0);
    }
}
