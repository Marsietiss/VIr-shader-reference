//! `vir-ref <folder or .case>.. [--only <text>] [--strict] [--quiet]`

use vir_shader_reference::cases::{check, files, hexs, parse};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};

enum Kind {
    Same,
    Differs,
    Refused,
}

fn judge(p: &Path) -> (Kind, String) {
    let text = match std::fs::read_to_string(p) {
        Ok(t) => t,
        Err(e) => return (Kind::Refused, format!("REFUSED  {}: {e}", p.display())),
    };
    let c = parse(&text);
    let open = |o: &[&str]| if o.is_empty() { String::new() } else { format!(" open: {o:?}") };
    match check(&c) {
        Err(e) => (Kind::Refused, format!("REFUSED  {}: {e}", c.name)),
        Ok(v) if v.diffs.is_empty() => (Kind::Same, format!("SAME     {} ({} bytes){}", c.name, v.bytes, open(&v.open))),
        Ok(v) => {
            let mut s = format!("DIFFERS  {}: {} of {} lane outputs{}", c.name, v.diffs.len(), v.bytes / c.lane_bytes.max(4), open(&v.open));
            for (k, j, chip, model) in v.diffs.iter().take(8) {
                s += &format!("\n         out {k} lane {j}: chip {} model {}", hexs(chip), hexs(model));
            }
            (Kind::Differs, s)
        }
    }
}

fn main() -> ExitCode {
    let (mut at, mut only, mut strict, mut quiet) = (Vec::<PathBuf>::new(), String::new(), false, false);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--only" => only = args.next().unwrap_or_default(),
            "--strict" => strict = true,
            "--quiet" => quiet = true,
            _ => at.push(a.into()),
        }
    }
    let mut list = Vec::new();
    for p in &at {
        match files(p, &only) {
            Ok(f) => list.extend(f),
            Err(e) => {
                eprintln!("{}: {e}", p.display());
                return ExitCode::from(2);
            }
        }
    }
    if list.is_empty() {
        eprintln!("usage: vir-ref <folder or .case>.. [--only <text in the file name>] [--strict] [--quiet]");
        return ExitCode::from(2);
    }
    let next = AtomicUsize::new(0);
    let jobs = std::thread::available_parallelism().map_or(1, |n| n.get()).div_ceil(2);
    let mut done: Vec<(usize, Kind, String)> = std::thread::scope(|s| {
        let hands: Vec<_> = (0..jobs)
            .map(|_| {
                s.spawn(|| {
                    let mut own = Vec::new();
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        let Some(p) = list.get(k) else { return own };
                        let (kind, text) = judge(p);
                        own.push((k, kind, text));
                    }
                })
            })
            .collect();
        hands.into_iter().flat_map(|h| h.join().expect("a case stopped the model")).collect()
    });
    done.sort_by_key(|d| d.0);
    let (mut same, mut differ, mut refused) = (0, 0, 0);
    for (_, kind, text) in &done {
        match kind {
            Kind::Same => same += 1,
            Kind::Differs => differ += 1,
            Kind::Refused => refused += 1,
        }
        if !quiet {
            println!("{text}");
        }
    }
    println!("{same} same, {differ} differ, {refused} refused, of {}", done.len());
    if strict && differ + refused > 0 { ExitCode::FAILURE } else { ExitCode::SUCCESS }
}
