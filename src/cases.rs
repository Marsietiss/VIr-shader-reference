//! Cases from a real RDNA 2 chip, and the model run on them. A case holds the machine code the chip
//! ran, the memory it started from, the groups' first SGPRs and the bytes the chip wrote. The model
//! runs the same code on the same memory and is compared byte for byte.
//!
//! Case file, one item a line: `name`, `wave64 0|1`, `vgprs n`, `threads x y z`, `ids n`,
//! `float_mode n`, `code <hex>`, `group <sgpr hex words>` (one line a group, run in order on the
//! same memory), `mem <addr hex> <hex bytes>`, `out <addr hex> <hex bytes the chip left>`,
//! `param <12 hex words>` (an attribute a line: P0, P10 and P20, four channels each; the chip's program
//! puts the same words into group memory, where its interpolation reads them),
//! `lds_bytes n` (group memory, 0 at the start), `lane_bytes n` (bytes of an output that belong to
//! one lane, for the report; 0 = none).

use crate::reference::{Dispatch, Memory, Order, Param, Start, run_from};
use std::path::Path;

#[derive(Default)]
pub struct Case {
    pub name: String,
    wave64: bool,
    vgprs: u16,
    threads: [u32; 3],
    ids: u8,
    float_mode: u8,
    code: Vec<u8>,
    groups: Vec<Vec<u32>>,
    mem: Vec<(u64, Vec<u8>)>,
    out: Vec<(u64, Vec<u8>)>,
    pub lane_bytes: usize,
    lds_bytes: u32,
    params: Vec<Param>,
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
    /// Output, lane, what the chip left, what the model left.
    pub diffs: Vec<(usize, usize, Vec<u8>, Vec<u8>)>,
    /// Rules the run leaned on that nothing settles.
    pub open: Vec<&'static str>,
}

pub fn check(c: &Case) -> Result<Verdict, String> {
    let mut mem = Memory(c.mem.clone());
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
        open.extend(r.open);
    }
    let mut v = Verdict { bytes: 0, diffs: Vec::new(), open: open.into_iter().collect() };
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
