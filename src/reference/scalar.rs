//! Scalar ALU: SOP1, SOP2, SOPC, SOPK.

use super::run::{EXEC, M0, R, Wave};
use crate::gfx10::Operand;

pub(super) fn alu(w: &mut Wave, name: &str, dst: Option<Operand>, src: &[Operand], imm: Option<u16>, k: bool) -> R<()> {
    let signed = name.ends_with("_i64");
    let (_, first, second) = crate::gfx10::salu_dwords_of(name);
    // A float constant of a 64-bit source is the double of that value, in whole-number operations
    // too (LLVM `isInlinableLiteral64`, one rule for OPERAND_REG_IMM_INT64 and _FP64); what a
    // 32-bit source reads is 32 bits wide (-8 is not a number of 64 bits in `s_add_u32`).
    let get = |w: &Wave, i: usize| -> R<u64> {
        let op = src.get(i).ok_or("a missing source")?;
        let wide = if i == 0 { first } else { second } == 2;
        match *op {
            Operand::Const(c @ 240..=248) if wide => Ok(super::vector::double(c)),
            _ => Ok(w.scalar(op, signed)? & if wide { u64::MAX } else { u32::MAX.into() }),
        }
    };
    if k {
        return with_constant(w, name, dst, src, imm.unwrap_or(0));
    }
    let wide = matches!(dst, Some(Operand::Scalar { dwords: 2, .. }));
    let all = if wide { u64::MAX } else { u32::MAX.into() };
    // EXEC: the new mask from the source and the old one; `wrexec` gives the new one back.
    let exec_op = name.rsplit_once('_').map_or("", |n| n.0);
    if let Some((op, back)) = exec_op
        .strip_prefix("s_")
        .and_then(|n| n.strip_suffix("_saveexec").map(|o| (o, false)).or_else(|| n.strip_suffix("_wrexec").map(|o| (o, true))))
    {
        let s = get(w, 0)?;
        let old = if wide { w.pair(EXEC) } else { w.s[EXEC].into() };
        let new = all
            & match op {
                "and" => s & old,
                "or" => s | old,
                "xor" => s ^ old,
                "andn2" => s & !old,
                "orn2" => s | !old,
                "nand" => !(s & old),
                "nor" => !(s | old),
                "xnor" => !(s ^ old),
                "andn1" => !s & old,
                "orn1" => !s | old,
                _ => return Err("not in the reference".to_owned()),
            };
        w.s[EXEC] = new as u32;
        if wide {
            w.s[EXEC + 1] = (new >> 32) as u32;
        }
        w.scc = new != 0;
        return w.set_op(dst, if back { new } else { old });
    }
    if let Some(test) = name.strip_prefix("s_cmp_") {
        let (a, b) = (get(w, 0)?, get(w, 1)?);
        w.scc = compare(test, a, b)?;
        return Ok(());
    }
    if let Some(bit) = name.strip_prefix("s_bitcmp") {
        let (a, b) = (get(w, 0)?, get(w, 1)?);
        let at = b & if name.ends_with("64") { 63 } else { 31 };
        w.scc = a >> at & 1 == u64::from(bit.starts_with('1'));
        return Ok(());
    }
    if let Some(kind) = name.strip_prefix("s_movrel") {
        // M0 is added to the number of the source, the destination or both (`_2`: each its own part)
        let m0 = w.s[M0];
        let (s, d) = match kind.rsplit_once('_').map_or("", |k| k.0) {
            "s" => (m0, 0),
            "d" => (0, m0),
            "sd_2" => (m0 & 0xff, m0 >> 16 & 0x3ff),
            _ => return Err("not in the reference".to_owned()),
        };
        let at = |op: Operand, by: u32| match op {
            Operand::Scalar { code, dwords } if u32::from(code) < 106 && by < 106 && u32::from(code) + by < 106 => {
                // a pair starts at an even register, whatever M0 says (chip, gfx1036)
                let code = code + by as u8;
                Ok(Operand::Scalar { code: if dwords == 2 { code & !1 } else { code }, dwords })
            }
            op => Err(format!("a relative move of {op:?} by {by}")),
        };
        let v = w.scalar(&at(src[0], s)?, false)?;
        let to = at(dst.ok_or("a destination")?, d)?;
        return w.set_op(Some(to), v);
    }
    let a = get(w, 0)?;
    let bits = if matches!(src[0], Operand::Scalar { dwords: 2, .. }) || name.ends_with("64") { 64 } else { 32 };
    let one = |w: &mut Wave, v: u64| w.set_op(dst, v & all);
    if src.len() == 1 {
        let (r, scc) = match name {
            "s_mov_b32" | "s_mov_b64" => (a, None),
            "s_cmov_b32" | "s_cmov_b64" => {
                return if w.scc { one(w, a) } else { Ok(()) };
            }
            "s_not_b32" | "s_not_b64" => (!a & all, Some(!a & all != 0)),
            "s_wqm_b32" | "s_wqm_b64" => {
                let any = (0..16).filter(|q| a >> (4 * q) & 15 != 0).fold(0u64, |r, q| r | 15 << (4 * q));
                (any, Some(any != 0))
            }
            "s_quadmask_b32" | "s_quadmask_b64" => {
                let any = (0..16).filter(|q| a >> (4 * q) & 15 != 0).fold(0u64, |r, q| r | 1 << q);
                (any, Some(any != 0))
            }
            "s_brev_b32" => ((a as u32).reverse_bits().into(), None),
            "s_brev_b64" => (a.reverse_bits(), None),
            "s_bcnt1_i32_b32" | "s_bcnt1_i32_b64" => (a.count_ones().into(), Some(a != 0)),
            "s_bcnt0_i32_b32" | "s_bcnt0_i32_b64" => {
                let n = bits - u64::from(a.count_ones());
                (n, Some(n != 0))
            }
            "s_ff1_i32_b32" | "s_ff1_i32_b64" => (if a == 0 { all } else { a.trailing_zeros().into() }, None),
            "s_ff0_i32_b32" | "s_ff0_i32_b64" => {
                let n = u64::from((!a).trailing_zeros());
                (if n >= bits { all } else { n }, None)
            }
            "s_flbit_i32_i64" => {
                let n = (a ^ (a as i64 >> 63) as u64).leading_zeros();
                (if n == 64 { all } else { n.into() }, None)
            }
            "s_flbit_i32_b32" => (if a == 0 { all } else { (a as u32).leading_zeros().into() }, None),
            "s_flbit_i32_b64" => (if a == 0 { all } else { a.leading_zeros().into() }, None),
            "s_flbit_i32" => {
                let x = a as u32;
                let n = (x ^ (x as i32 >> 31) as u32).leading_zeros();
                (if n == 32 { all } else { n.into() }, None)
            }
            // SCC stays (chip, gfx1036)
            "s_sext_i32_i8" => (a as i8 as u32 as u64, None),
            "s_sext_i32_i16" => (a as i16 as u32 as u64, None),
            "s_abs_i32" => {
                let r = (a as i32).unsigned_abs();
                (r.into(), Some(r != 0))
            }
            "s_bitset0_b32" | "s_bitset1_b32" | "s_bitset0_b64" | "s_bitset1_b64" => {
                let Some(d) = dst else { return Err("a destination".to_owned()) };
                let (old, bit) = (w.scalar(&d, false)?, 1u64 << (a & if wide { 63 } else { 31 }));
                (if name.contains("set1") { old | bit } else { old & !bit }, None)
            }
            "s_bitreplicate_b64_b32" => {
                ((0..32).filter(|i| a >> i & 1 == 1).fold(0u64, |r, i| r | 3 << (2 * i)), None)
            }
            _ => return Err("not in the reference".to_owned()),
        };
        if let Some(s) = scc {
            w.scc = s;
        }
        return one(w, r);
    }
    let b = get(w, 1)?;
    let (x, y) = (a as u32, b as u32);
    let (i, j) = (x as i32, y as i32);
    let carry = u64::from(w.scc);
    let sh = b & (bits - 1);
    let logic = |r: u64| (r & all, Some(r & all != 0));
    let (r, scc) = match name {
        "s_add_u32" => (a + b, Some(a + b > u32::MAX.into())),
        "s_addc_u32" => (a + b + carry, Some(a + b + carry > u32::MAX.into())),
        "s_sub_u32" => (a.wrapping_sub(b), Some(b > a)),
        "s_subb_u32" => (a.wrapping_sub(b).wrapping_sub(carry), Some(b + carry > a)),
        "s_add_i32" => (i.wrapping_add(j) as u32 as u64, Some(i.checked_add(j).is_none())),
        "s_sub_i32" => (i.wrapping_sub(j) as u32 as u64, Some(i.checked_sub(j).is_none())),
        "s_min_i32" => (i.min(j) as u32 as u64, Some(i < j)),
        "s_max_i32" => (i.max(j) as u32 as u64, Some(i > j)),
        "s_min_u32" => (a.min(b), Some(a < b)),
        "s_max_u32" => (a.max(b), Some(a > b)),
        "s_cselect_b32" | "s_cselect_b64" => (if w.scc { a } else { b }, None),
        "s_and_b32" | "s_and_b64" => logic(a & b),
        "s_or_b32" | "s_or_b64" => logic(a | b),
        "s_xor_b32" | "s_xor_b64" => logic(a ^ b),
        "s_andn2_b32" | "s_andn2_b64" => logic(a & !b),
        "s_orn2_b32" | "s_orn2_b64" => logic(a | !b),
        "s_nand_b32" | "s_nand_b64" => logic(!(a & b)),
        "s_nor_b32" | "s_nor_b64" => logic(!(a | b)),
        "s_xnor_b32" | "s_xnor_b64" => logic(!(a ^ b)),
        "s_lshl_b32" | "s_lshl_b64" => logic(a << sh),
        "s_lshr_b32" | "s_lshr_b64" => logic(a >> sh),
        "s_ashr_i32" => logic((i >> sh) as u32 as u64),
        "s_ashr_i64" => logic(((a as i64) >> sh) as u64),
        "s_bfm_b32" => (((1u64 << (a & 31)) - 1) << (b & 31), None),
        "s_bfm_b64" => (((1u64 << (a & 63)) - 1) << (b & 63), None),
        "s_mul_i32" => (x.wrapping_mul(y).into(), None),
        "s_mul_hi_u32" => ((a * b) >> 32, None),
        "s_mul_hi_i32" => ((i64::from(i) * i64::from(j)) as u64 >> 32, None),
        "s_bfe_u32" | "s_bfe_i32" | "s_bfe_u64" | "s_bfe_i64" => {
            // (offset in the low bits of the second source, width in its bits 16 to 22; a signed
            // field that runs past the top ends there, with the top bit as its sign: chip, gfx1036)
            let (at, n) = (b & (bits - 1), b >> 16 & 127);
            let n = n.min(bits - at);
            let field = a >> at & if n >= 64 { u64::MAX } else { (1 << n) - 1 };
            let signed = name.contains("_i") && n > 0 && n < 64;
            let r = if signed && field >> (n - 1) & 1 == 1 { field | u64::MAX << n } else { field };
            logic(r)
        }
        "s_absdiff_i32" => {
            let d = i.wrapping_sub(j);
            let r = if d < 0 { d.wrapping_neg() } else { d } as u32;
            (r.into(), Some(r != 0))
        }
        "s_pack_ll_b32_b16" => (a & 0xffff | (b & 0xffff) << 16, None),
        "s_pack_lh_b32_b16" => (a & 0xffff | b & 0xffff_0000, None),
        "s_pack_hh_b32_b16" => (a >> 16 | b & 0xffff_0000, None),
        n => {
            let Some(s) = n.strip_prefix("s_lshl").and_then(|n| n.strip_suffix("_add_u32")).and_then(|n| n.parse::<u32>().ok()) else {
                return Err("not in the reference".to_owned());
            };
            let r = (a << s) + b;
            (r, Some(r > u32::MAX.into()))
        }
    };
    if let Some(s) = scc {
        w.scc = s;
    }
    one(w, r)
}

/// `eq_i32`...: the test and the type of a compare.
pub(super) fn compare(test: &str, a: u64, b: u64) -> R<bool> {
    use std::cmp::Ordering::{Equal, Greater, Less};
    let (op, ty) = test.split_once('_').ok_or("a compare")?;
    let o = match ty {
        "i16" => (a as i16).cmp(&(b as i16)),
        "u16" => (a as u16).cmp(&(b as u16)),
        "i32" => (a as i32).cmp(&(b as i32)),
        "i64" => (a as i64).cmp(&(b as i64)),
        "u32" => (a as u32).cmp(&(b as u32)),
        "u64" => a.cmp(&b),
        _ => return Err(format!("a compare of {ty}")),
    };
    Ok(match op {
        "f" => false,
        "eq" => o == Equal,
        "lg" | "ne" => o != Equal,
        "gt" => o == Greater,
        "ge" => o != Less,
        "lt" => o == Less,
        "le" => o != Greater,
        "t" | "tru" => true,
        _ => return Err(format!("the compare {op}")),
    })
}

/// SOPK: a 16-bit constant, by sign but in the unsigned compares.
fn with_constant(w: &mut Wave, name: &str, dst: Option<Operand>, src: &[Operand], imm: u16) -> R<()> {
    let k = imm as i16 as i32;
    if let Some(test) = name.strip_prefix("s_cmpk_") {
        let a = w.scalar(&src[0], false)?;
        w.scc = compare(test, a, if test.ends_with("u32") { imm.into() } else { k as u32 as u64 })?;
        return Ok(());
    }
    let old = |w: &Wave| dst.ok_or_else(|| "a destination".to_owned()).and_then(|d| w.scalar(&d, false)).map(|v| v as i32);
    match name {
        "s_movk_i32" => w.set_op(dst, k as u32 as u64),
        "s_cmovk_i32" => if w.scc { w.set_op(dst, k as u32 as u64) } else { Ok(()) },
        "s_addk_i32" => {
            let a = old(w)?;
            w.scc = a.checked_add(k).is_none();
            w.set_op(dst, a.wrapping_add(k) as u32 as u64)
        }
        "s_mulk_i32" => {
            let a = old(w)?;
            w.set_op(dst, a.wrapping_mul(k) as u32 as u64)
        }
        "s_setreg_imm32_b32" | "s_setreg_b32" => {
            // (register in bits 5:0, first bit in 10:6, width less one in 15:11)
            let (id, at, n) = (imm & 63, imm >> 6 & 31, (imm >> 11) + 1);
            let v = w.scalar(&src[0], false)? as u32;
            match id {
                1 => {
                    let field = (((1u64 << n) - 1) << at) as u32;
                    w.mode = w.mode & !field | v << at & field;
                    Ok(())
                }
                // FLAT_SCRATCH, which no instruction here reads
                20 | 21 => Ok(()),
                _ => Err(format!("hardware register {id}")),
            }
        }
        "s_getreg_b32" => {
            let (id, at, n) = (imm & 63, imm >> 6 & 31, (imm >> 11) + 1);
            let v = match id {
                1 => u64::from(w.mode),
                _ => return Err(format!("hardware register {id}")),
            };
            w.set_op(dst, v >> at & ((1 << n) - 1))
        }
        "s_version" => Ok(()),
        "s_waitcnt_vscnt" | "s_waitcnt_vmcnt" | "s_waitcnt_expcnt" | "s_waitcnt_lgkmcnt" => Ok(()),
        _ => Err("not in the reference".to_owned()),
    }
}

/// M0 as the index a relative move adds.
pub(super) fn index(w: &Wave) -> usize {
    w.s[M0] as usize
}
