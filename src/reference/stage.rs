//! What a graphics program has besides a compute program: registers the fixed functions fill,
//! vertex attributes to interpolate, exports and messages.

use super::num::{F16, F32, Num, add, mul, value};
use super::run::{Machine, M0, R, Wave};
use super::vector::{finish, rules};
use crate::gfx10::{Fields, Operand, Valu};

/// One attribute of a primitive as the hardware holds it: the dwords of P0, P10 (P1 - P0) and
/// P20 (P2 - P0) for x, y, z, w. Halves are packed two to a dword.
pub type Param = [[u32; 4]; 3];

/// What a wave starts with besides [`super::Dispatch`]'s registers.
#[derive(Debug, Clone, Default)]
pub struct Start {
    /// By register, then by lane of the group: in place of the thread ids.
    pub vgprs: Vec<Vec<u32>>,
    /// By attribute number. (One primitive for all lanes.)
    pub params: Vec<Param>,
    /// A scalar register that also holds the wave's number in the group, and from which bit (a
    /// merged stage's `s3`, bit 24).
    pub wave_info: Option<(u8, u8)>,
}

/// One `exp`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Export {
    pub wave: usize,
    /// 0-7 colours, 8 depth, 9 none, 12-16 positions, 20 the primitive, 32-63 parameters.
    pub target: u8,
    pub done: bool,
    /// EXEC is the mask of pixels that live.
    pub valid_mask: bool,
    /// EXEC.
    pub lanes: u64,
    /// The enabled channels, a value per lane (0 outside EXEC); 16 bits each where `halves`.
    pub channels: [Option<Vec<u32>>; 4],
    pub halves: bool,
}

pub(super) fn export(m: &mut Machine, w: &Wave, fields: &Fields) -> R<()> {
    let &Fields::Exp { target, src, compr, done, vm } = fields else { return Err("an export".to_owned()) };
    let mut channels = [const { None }; 4];
    for (i, (to, from)) in channels.iter_mut().zip(src).enumerate() {
        let Some(from) = from else { continue };
        let Operand::Vector { reg, .. } = from else { return Err("an export's source".to_owned()) };
        let shift = if compr { 16 * (i % 2) } else { 0 };
        let mask = if compr { 0xffff } else { u32::MAX };
        let values = (0..m.lanes).map(|l| if w.has(l) { w.vreg(reg.into())[l] >> shift & mask } else { 0 });
        *to = Some(values.collect());
    }
    m.exports.push(Export { wave: m.wave, target, done, valid_mask: vm, lanes: w.exec(), channels, halves: compr });
    Ok(())
}

pub(super) fn message(m: &mut Machine, w: &Wave, imm: u16) {
    m.messages.push((imm, w.s[M0]));
}

fn attribute(m: &Machine, op: &Operand) -> R<([u32; 3], bool)> {
    let Operand::Attr { index, chan, high } = *op else { return Err("an attribute".to_owned()) };
    let p = m.params.get(usize::from(index)).ok_or_else(|| format!("attribute {index} is not given"))?;
    Ok((p.map(|p| p[usize::from(chan)]), high))
}

fn register(op: &Operand) -> R<usize> {
    match *op {
        Operand::Vector { reg, .. } => Ok(reg.into()),
        _ => Err("a register".to_owned()),
    }
}

/// `v_interp_*_f32`. Each step is fused, with one rounding: gfx1036, 57,344 steps from a compute
/// program (`builds\igpu-oracle\interp2.py`), and two other emulators' tools; the guide says "muladd".
pub(super) fn interpolate(m: &mut Machine, w: &mut Wave, name: &str, dst: &Operand, src: &Operand, attr: &Operand) -> R<()> {
    let ([p0, p10, p20], _) = attribute(m, attr)?;
    let to = register(dst)?;
    let mode = w.mode;
    let single = |x: u32| value(x.into(), F32, rules(mode, F32).1);
    let on = w.exec();
    for lane in (0..m.lanes).filter(|&l| on >> l & 1 == 1) {
        let x = if name == "v_interp_mov_f32" {
            match *src {
                Operand::Const(0) => p10,
                Operand::Const(1) => p20,
                Operand::Const(2) => p0,
                _ => return Err("the parameter of an attribute".to_owned()),
            }
        } else {
            let weight = single(w.vreg(register(src)?)[lane]);
            let (p, sum) = match name {
                "v_interp_p1_f32" => (p10, p0),
                "v_interp_p2_f32" => (p20, w.vreg(to)[lane]),
                _ => return Err("not in the reference".to_owned()),
            };
            let x = finish(mode, add(mul(single(p), weight), single(sum), rules(mode, F32).0), F32, 0, false) as u32;
            // (the host interpolates by its own unit: a last place of the largest vertex value)
            let moved = if name == "v_interp_p2_f32" { super::num::nudge() } else { 0.0 };
            if moved == 0.0 {
                x
            } else {
                let size = [p0, p10, p20].map(|v| f32::from_bits(v).abs()).into_iter().fold(0.0, f32::max);
                ((f64::from(f32::from_bits(x)) + moved * f64::from(size) * f64::from(f32::EPSILON)) as f32).to_bits()
            }
        };
        w.v[to][lane] = x;
    }
    Ok(())
}

/// The 16-bit forms, in VOP3: source 0 the attribute, source 1 the weight.
pub(super) fn interpolate_half(m: &mut Machine, w: &mut Wave, name: &str, v: &Valu) -> R<()> {
    let ([p0, p10, p20], high) = attribute(m, v.src.first().ok_or("an attribute")?)?;
    let to = register(&v.dst.ok_or("a result")?)?;
    let mode = w.mode;
    let single = |x: u32| value(x.into(), F32, rules(mode, F32).1);
    let part = |x: u32| value(u64::from(x >> if high { 16 } else { 0 } & 0xffff), F16, rules(mode, F16).1);
    let signed = |i: usize, x: u32| {
        let x = if v.abs >> i & 1 == 1 { x & 0x7fff_ffff } else { x };
        if v.neg >> i & 1 == 1 { x ^ 0x8000_0000 } else { x }
    };
    let read = |w: &Wave, i: usize, lane: usize| -> R<u32> {
        Ok(signed(i, w.vreg(register(v.src.get(i).ok_or("a source")?)?)[lane]))
    };
    let on = w.exec();
    for lane in (0..m.lanes).filter(|&l| on >> l & 1 == 1) {
        let weight = single(read(w, 1, lane)?);
        let fused = |p: Num, sum: Num, f| add(mul(p, weight), sum, rules(mode, f).0);
        match name {
            "v_interp_p1ll_f16" => {
                w.v[to][lane] = finish(mode, fused(part(p10), part(p0), F32), F32, v.omod, v.clamp) as u32;
            }
            // P0 from a register, of the same half as the attribute's
            "v_interp_p1lv_f16" => {
                let x = w.vreg(register(v.src.get(2).ok_or("a source")?)?)[lane];
                let x = if v.abs >> 2 & 1 == 1 { x & 0x7fff_7fff } else { x };
                let sum = part(if v.neg >> 2 & 1 == 1 { x ^ 0x8000_8000 } else { x });
                w.v[to][lane] = finish(mode, fused(part(p10), sum, F32), F32, v.omod, v.clamp) as u32;
            }
            "v_interp_p2_f16" => {
                let sum = single(read(w, 2, lane)?);
                // the attribute is a single by the time it is multiplied, so its NaN is made quiet
                // on the way back to a half (chip, gfx1036)
                let p = match part(p20) {
                    Num::Nan(n) => Num::Nan(super::num::Payload { p: F32.p, ..n }),
                    p => p,
                };
                let h = finish(mode, fused(p, sum, F16), F16, v.omod, v.clamp) as u32;
                let old = w.vreg(to)[lane];
                w.v[to][lane] = if v.opsel >> 3 & 1 == 1 { old & 0xffff | h << 16 } else { old & 0xffff_0000 | h };
            }
            _ => return Err("not in the reference".to_owned()),
        }
    }
    Ok(())
}
