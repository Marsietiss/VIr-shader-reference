//! Case files: a program, the memory and registers it starts from and, if known, the bytes it should
//! leave. One item a line:
//!
//! `name`, `wave64 0|1`, `vgprs n`, `threads x y z`, `ids n` (thread id components in v0..), `float_mode n`,
//! `code <hex>`, `group <sgpr hex words>` (one line a group, run in order on the same memory),
//! `mem <addr hex> <hex bytes>`, `fill <addr hex> <bytes> <seed> [<and hex> <or hex>]` (memory of
//! made-up dwords, [`fill`]), `out <addr hex> <hex bytes that are right>`, `param <12 hex words>` (an
//! attribute a line: P0, P10 and P20, four channels each), `lds_bytes n` (group memory, 0 at the start),
//! `lane_bytes n` (bytes of an output that belong to one lane, for the report).

use std::path::Path;

use crate::reference::{Dispatch, Export, Memory, Order, Param, Start, run_from};

/// One program with its memory, registers and (if known) right answers.
#[derive(Default)]
pub struct Case {
    pub name: String,
    pub wave64: bool,
    pub vgprs: u16,
    pub threads: [u32; 3],
    pub ids: u8,
    pub float_mode: u8,
    pub code: Vec<u8>,
    pub groups: Vec<Vec<u32>>,
    pub mem: Vec<(u64, Vec<u8>)>,
    pub out: Vec<(u64, Vec<u8>)>,
    pub lane_bytes: usize,
    pub lds_bytes: u32,
    pub params: Vec<Param>,
}

/// Made-up memory: dword `i` is `i + seed` mixed, under two masks (chip/viewprobe.py `Fill`).
pub fn fill(bytes: usize, seed: u32, and: u32, or: u32) -> Vec<u8> {
    let mix = |i: u32| {
        let h = i.wrapping_add(seed).wrapping_mul(0x9e37_79b1);
        let h = (h ^ h >> 15).wrapping_mul(0x85eb_ca6b);
        (h ^ h >> 13) & and | or
    };
    (0..(bytes as u32).div_ceil(4)).flat_map(|i| mix(i).to_le_bytes()).take(bytes).collect()
}

fn hex(s: &str) -> Vec<u8> {
    (0..s.len() / 2).map(|k| u8::from_str_radix(&s[2 * k..2 * k + 2], 16).expect("hex byte")).collect()
}

pub fn parse(text: &str) -> Case {
    let mut c = Case { ids: 1, float_mode: 0xc0, ..Case::default() };
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let mut w = line.split_whitespace();
        let key = w.next().unwrap_or_default();
        let rest: Vec<&str> = w.collect();
        let num = |k: usize| rest[k].parse::<u64>().expect("number");
        let addr = |k: usize| u64::from_str_radix(rest[k], 16).expect("address");
        match key {
            "name" => c.name = rest.join(" "),
            "wave64" => c.wave64 = num(0) == 1,
            "vgprs" => c.vgprs = num(0) as u16,
            "threads" => c.threads = [num(0) as u32, num(1) as u32, num(2) as u32],
            "ids" => c.ids = num(0) as u8,
            "float_mode" => c.float_mode = num(0) as u8,
            "code" => c.code = hex(rest[0]),
            "group" => c.groups.push(rest.iter().map(|x| u32::from_str_radix(x, 16).expect("sgpr")).collect()),
            "mem" => c.mem.push((addr(0), hex(rest.get(1).copied().unwrap_or_default()))),
            "fill" => {
                let mask = |k: usize, none: u32| rest.get(k).map_or(none, |x| u32::from_str_radix(x, 16).expect("a mask"));
                c.mem.push((addr(0), fill(num(1) as usize, num(2) as u32, mask(3, u32::MAX), mask(4, 0))));
            }
            "out" => c.out.push((addr(0), hex(rest[1]))),
            "lane_bytes" => c.lane_bytes = num(0) as usize,
            "lds_bytes" => c.lds_bytes = num(0) as u32,
            "param" => {
                let x: Vec<u32> = rest.iter().map(|x| u32::from_str_radix(x, 16).expect("a vertex value")).collect();
                c.params.push([0, 4, 8].map(|k| [x[k], x[k + 1], x[k + 2], x[k + 3]]));
            }
            other => panic!("unknown case line {other}"),
        }
    }
    c
}

/// Equal bytes, the differing ones (offset in the output, chip, model), and the run's open rules.
pub struct Verdict {
    pub bytes: usize,
    pub diffs: Vec<(usize, usize, Vec<u8>, Vec<u8>)>,
    pub open: Vec<&'static str>,
    pub exports: Vec<Export>,
    pub steps: u64,
    /// The memory after the run.
    pub mem: Memory,
}

/// Runs a case and compares what it says the outputs should be.
pub fn check(c: &Case) -> Result<Verdict, String> {
    let mut mem = Memory(c.mem.clone());
    let (mut exports, mut steps) = (Vec::new(), 0);
    let mut open = std::collections::BTreeSet::new();
    for sgprs in &c.groups {
        let d = Dispatch {
            wave64: c.wave64,
            vgprs: c.vgprs,
            threads: c.threads,
            sgprs: sgprs.clone(),
            ids: c.ids,
            lds_bytes: c.lds_bytes,
            float_mode: c.float_mode,
            order: Order::Forward,
            limit: 1 << 24,
        };
        let r = run_from(&c.code, &d, &Start { params: c.params.clone(), ..Start::default() }, &mut mem)?;
        exports.extend(r.exports);
        steps += r.steps;
        open.extend(r.open);
    }
    let mut v = Verdict { bytes: 0, diffs: Vec::new(), open: open.into_iter().collect(), exports, steps, mem: Memory::default() };
    for (k, (at, chip)) in c.out.iter().enumerate() {
        let lane = c.lane_bytes.max(4);
        for (j, want) in chip.chunks(lane).enumerate() {
            let mut got = Vec::with_capacity(want.len());
            for b in 0..want.len() {
                got.push(mem.read(at + (j * lane + b) as u64, 1)? as u8);
            }
            v.bytes += want.len();
            if got != want {
                v.diffs.push((k, j, want.to_vec(), got));
            }
        }
    }
    v.mem = mem;
    Ok(v)
}

pub fn hexs(b: &[u8]) -> String {
    b.chunks(4).map(|w| w.iter().rev().map(|x| format!("{x:02x}")).collect::<String>()).collect::<Vec<_>>().join(" ")
}

/// Every `*.case` under the folder (or the file itself), sorted.
pub fn files(at: &Path, only: &str) -> std::io::Result<Vec<std::path::PathBuf>> {
    if at.is_file() {
        return Ok(vec![at.to_owned()]);
    }
    let mut list = Vec::new();
    for e in std::fs::read_dir(at)? {
        let p = e?.path();
        if p.is_dir() {
            list.extend(files(&p, only)?);
        } else if p.extension().is_some_and(|x| x == "case") && p.file_name().is_some_and(|n| n.to_string_lossy().contains(only)) {
            list.push(p);
        }
    }
    list.sort();
    Ok(list)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn made_up_memory_is_what_the_probe_made() {
        // (viewprobe.fill(12, 7))
        assert_eq!(fill(10, 7, u32::MAX, 0), [0xcf, 0xe4, 0x7c, 0x75, 0x4b, 0x5d, 0xff, 0x90, 0x35, 0xba]);
    }

    /// Must-fail control of the comparison itself: a planted wrong chip byte is found.
    #[test]
    fn a_planted_difference_is_found() {
        // s_endpgm only: memory is left as it was, so the 'chip' bytes must equal the start.
        let mut c = Case { name: "planted".into(), vgprs: 4, threads: [32, 1, 1], ids: 1, float_mode: 0xc0, lane_bytes: 4, ..Case::default() };
        c.code = 0xbf81_0000u32.to_le_bytes().to_vec();
        c.groups.push(vec![0; 4]);
        c.mem.push((0x1000, vec![1, 2, 3, 4, 5, 6, 7, 8]));
        c.out.push((0x1000, vec![1, 2, 3, 4, 5, 6, 7, 8]));
        assert!(check(&c).expect("runs").diffs.is_empty());
        c.out[0].1[5] = 0xff;
        let v = check(&c).expect("runs");
        assert_eq!(v.diffs.len(), 1);
        assert_eq!(v.diffs[0].1, 1);
    }
}
