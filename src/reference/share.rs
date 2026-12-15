//! The data share: group memory, and the lane swizzles that go through it.

use super::num::{F32, add, round, value};
use super::run::{Machine, R, Wave, atomic, atomic_wide};
use super::vector::{put, rules, vgpr};
use crate::gfx10::Operand;

pub(super) fn ds(
    m: &mut Machine,
    w: &mut Wave,
    name: &str,
    dst: Option<Operand>,
    addr: Option<Operand>,
    data: &[Operand],
    offset: [u8; 2],
) -> R<()> {
    let imm = u32::from(offset[0]) | u32::from(offset[1]) << 8;
    let lanes = m.on(w);
    let at = *w.vreg(vgpr(addr)?.0);
    let reg = |k: usize| vgpr(data.get(k).copied()).map(|r| r.0);
    if name == "ds_swizzle_b32" || name == "ds_bpermute_b32" {
        // (the swizzle's value is the address operand)
        let swizzles = name == "ds_swizzle_b32";
        let from = if swizzles { at } else { *w.vreg(reg(0)?) };
        let to = vgpr(dst)?.0;
        for &l in &lanes {
            let s = if swizzles {
                if imm >> 13 == 6 && imm & 31 != 0 {
                    m.open.insert("ds_swizzle_b32's masked rotation (the guide's examples and formula differ)");
                }
                swizzle(imm, l)
            } else {
                // (the guide takes the lane from all 64; compilers for these cards keep to the
                // half, as the hardware is said to)
                let s = at[l].wrapping_add(imm) as usize / 4;
                if m.wave64 && s % 64 / 32 != l / 32 {
                    m.open.insert("whether ds_bpermute_b32 reaches lanes of the other half");
                }
                l & 32 | s % 32
            };
            let x = if s < m.lanes && w.has(s) { from[s] } else { 0 };
            put(w, to, l, x);
        }
        return Ok(());
    }
    if name == "ds_permute_b32" {
        // (each lane sends its value to a lane of its half; of several the last counts, none is 0. The
        // value's operand is the second)
        let (value, to) = (*w.vreg(reg(0)?), vgpr(dst)?.0);
        let mut got = [0; 64];
        for l in (0..m.lanes).filter(|&l| w.has(l)) {
            let s = at[l].wrapping_add(imm) as usize / 4;
            got[l & 32 | s % 32] = value[l];
        }
        for &l in &lanes {
            put(w, to, l, got[l]);
        }
        return Ok(());
    }
    // `read2`, `write2`, `wrxchg2`: two places, each its own offset in elements.
    let pair = ["read2", "write2", "wrxchg2"].iter().any(|p| name.contains(p));
    let kind = name.trim_end_matches("_d16_hi").trim_end_matches("_d16").rsplit('_').next().unwrap_or("");
    let size: u64 = kind[1..].parse::<u64>().map_err(|_| "not in the reference")? / 8;
    let stem = name.trim_start_matches("ds_").split('_').next().unwrap_or("");
    for &l in &lanes {
        // (32 bits, as a plain sum: a place below 0 and an offset that brings it back is inside. LLVM folds
        // offsets so for every hardware after the first of this line)
        let from = |offset: u64| u64::from(at[l].wrapping_add(offset as u32));
        let places = if pair {
            let unit = size * if name.contains("st64") { 64 } else { 1 };
            offset.iter().map(|&o| from(u64::from(o) * unit)).collect()
        } else {
            vec![from(u64::from(imm))]
        };
        let mut back = Vec::new();
        for (k, p) in places.into_iter().enumerate() {
            // (what an address off its size gives hangs on a mode the program does not show)
            if p % size.next_power_of_two().min(8) != 0 && (size < 12 || p % 4 != 0) {
                return Err(format!("a group memory address off its size ({p:#x})"));
            }
            // (out of range: a read gives 0, a write is dropped; one element counts as a whole)
            let inside = p + size <= m.lds.len() as u64;
            let n = size as usize;
            let mut old = [0; 16];
            if inside {
                old[..n].copy_from_slice(&m.lds[p as usize..p as usize + n]);
            }
            let old = u128::from_le_bytes(old);
            let operand = |k: usize| -> R<u128> {
                let r = reg(k)?;
                Ok((0..n.div_ceil(4)).fold(0, |x, h| x | u128::from(w.vreg(r + h)[l]) << (32 * h)))
            };
            let words = |x: u128| (0..n.div_ceil(4)).map(move |h| (x >> (32 * h)) as u32);
            let new = match stem {
                _ if stem.starts_with("read") => {
                    back.extend(words(match kind {
                        "i16" => u128::from(old as i16 as u32),
                        "i8" => u128::from(old as i8 as u32),
                        _ => old,
                    }));
                    continue;
                }
                _ if stem.starts_with("write") => operand(k)? >> if name.ends_with("d16_hi") { 16 } else { 0 },
                _ => {
                    back.extend(words(old));
                    let (x, y) = (operand(if pair { k } else { 0 })?, if data.len() > 1 { operand(1)? } else { 0 });
                    let signed = kind.starts_with('i');
                    let float = kind.starts_with('f');
                    let both = |op: &str, x: u128, y: u128| -> R<u128> {
                        Ok(if n == 8 { atomic_wide(op, old as u64, x as u64, y as u64)?.into() } else { atomic(op, old as u32, x as u32, y as u32)?.into() })
                    };
                    match stem {
                        "wrxchg" | "wrxchg2" | "wrxchg2st64" => x,
                        // (the first source is compared, the second written)
                        "cmpst" => both(if float { "fcmpswap" } else { "cmpswap" }, y, x)?,
                        "mskor" => old & !x | y,
                        "add" if float && n == 4 => {
                            let (_, flush_in, flush) = rules(w.mode, F32);
                            let v = |x: u128| value(x as u64, F32, flush_in);
                            // (a NaN is made quiet)
                            let r = round(add(v(x), v(old), 0), F32, 0, flush);
                            (r | if F32.is_nan(r) { 1 << 22 } else { 0 }).into()
                        }
                        "min" | "max" => both(&format!("{}{stem}", if float { "f" } else if signed { "s" } else { "u" }), x, 0)?,
                        _ => both(stem, x, 0)?,
                    }
                }
            };
            if inside {
                m.lds[p as usize..p as usize + n].copy_from_slice(&new.to_le_bytes()[..n]);
            }
        }
        let Some(d) = dst else { continue };
        let to = vgpr(Some(d))?.0;
        for (k, x) in back.into_iter().enumerate() {
            let old = w.vreg(to + k)[l];
            let x = match name {
                _ if name.ends_with("d16_hi") => old & 0xffff | x << 16,
                _ if name.ends_with("d16") => old & 0xffff_0000 | x & 0xffff,
                _ => x,
            };
            put(w, to + k, l, x);
        }
    }
    Ok(())
}

/// The lane `ds_swizzle_b32` reads for `lane`.
fn swizzle(offset: u32, lane: usize) -> usize {
    let (i, half) = (lane as u32 & 31, lane as u32 & 32);
    let mask = offset & 31;
    let j = if offset >= 0xe000 {
        // FFT
        i.reverse_bits() >> 27 >> mask.count_ones() | i & mask
    } else if offset >= 0xc000 {
        // rotate
        let by = offset >> 5 & 31;
        let by = if offset >> 10 & 1 == 1 { 32 - by } else { by };
        i & mask | (i + by) & 31 & !mask
    } else if offset >> 15 == 1 {
        // each quad
        i & !3 | offset >> (2 * (i & 3)) & 3
    } else {
        (i & mask | offset >> 5 & 31) ^ offset >> 10 & 31
    };
    (j & 31 | half) as usize
}
