//! The ray-tracing node test: one ray against one node, `image_bvh_intersect_ray` and
//! `image_bvh64_intersect_ray`.
//!
//! What a chip of the console's family does (gfx1036, through `builds\igpu-oracle`: ry17.py, bx3.py, bx6.py), bit
//! for bit: every step is a single cut toward zero. Public descriptions of the instruction say nothing of the
//! roundings, of a miss's other words, of edges or of equal distances; that the console's chip does the same
//! is likely and not proven. It is another way than the translator's lowering (`emit/intersect.rs`).
//!
//! The order of two boxes entered at one distance is the one answer a walk can lean on without a fault of
//! its own: [`other_order`] gives it the other way, so that such a result is seen.

use super::run::{Machine, R, Wave};
use super::vector::{put, vgpr};
use crate::gfx10::{Fields, Operand};

thread_local! {
    static OTHER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether [`other_order`] runs: what the descriptions leave open elsewhere takes its second answer too.
pub(super) fn is_other() -> bool {
    OTHER.get()
}

/// Runs `f` with boxes entered at one distance returned in the other order.
pub fn other_order<T>(f: impl FnOnce() -> T) -> T {
    let was = OTHER.replace(true);
    let out = f();
    OTHER.set(was);
    out
}

const NONE: u32 = u32::MAX;
/// The node's vertices of triangles 0 to 3.
const CORNERS: [[u64; 3]; 4] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]];

type V3 = [f32; 3];

struct Ray {
    extent: f32,
    origin: V3,
    direction: V3,
    inverse: V3,
}

impl Ray {
    /// A ray that is no ray meets nothing.
    fn bad(&self) -> bool {
        self.extent.is_nan() || self.origin.iter().any(|x| !x.is_finite()) || self.direction.iter().chain(&self.inverse).any(|x| x.is_nan())
    }
}

/// `x` as a single, cut toward zero: past the largest one that one, under the least normal one 0.
fn cut(x: f64) -> f32 {
    let r = x as f32;
    let r = if f64::from(r).abs() > x.abs() { f32::from_bits(r.to_bits() - 1) } else { r };
    flushed(r)
}

fn flushed(x: f32) -> f32 {
    if x.abs() < f32::MIN_POSITIVE { 0.0 } else { x }
}

fn mul(a: f32, b: f32) -> f32 {
    cut(f64::from(a) * f64::from(b))
}

fn add(a: f32, b: f32) -> f32 {
    let (a, b) = (f64::from(a), f64::from(b));
    let s = a + b;
    // (what the double could not hold: where it leans toward zero, the sum is cut from just under `s`)
    let t = s - a;
    let rest = (a - (s - t)) + (b - t);
    cut(if s.is_finite() && rest != 0.0 && (rest > 0.0) != (s > 0.0) { f64::from_bits(s.to_bits() - 1) } else { s })
}

fn sub(a: f32, b: f32) -> f32 {
    add(a, -b)
}

/// -1, 0 or 1; a NaN is 0.
fn sign(x: f32) -> i32 {
    i32::from(x > 0.0) - i32::from(x < 0.0)
}

/// Adds a line to the file `LARP_REFERENCE_RAYS` names, if it names one.
pub fn note(text: impl FnOnce() -> String) {
    static AT: std::sync::OnceLock<Option<std::fs::File>> = std::sync::OnceLock::new();
    if let Some(mut f) = AT.get_or_init(|| std::fs::File::create(std::env::var("LARP_REFERENCE_RAYS").ok()?).ok()).as_ref() {
        std::io::Write::write_all(&mut f, text().as_bytes()).expect("LARP_REFERENCE_RAYS");
    }
}

pub(super) fn intersect(m: &mut Machine, w: &mut Wave, name: &str, fields: &Fields) -> R<()> {
    let Fields::Image { data, addr, rsrc, dmask: 0xf, r128: true, unorm: true, a16: false, d16: false, .. } = fields else {
        return Err("a node test in another form than the guide's".to_owned());
    };
    let Operand::Scalar { code, .. } = *rsrc else { return Err("a structure outside the scalars".to_owned()) };
    let d: [u32; 4] = std::array::from_fn(|k| w.s[usize::from(code) + k]);
    let on: Vec<usize> = (0..m.lanes).filter(|&l| w.has(l)).collect();
    if on.is_empty() {
        return Ok(());
    }
    if d[3] >> 28 != 8 {
        return Err(format!("a structure descriptor of type {}", d[3] >> 28));
    }
    // (clear: a triangle's number and whether it is met, in place of its weights)
    let weights = d[3] >> 24 & 1 == 1;
    let base = (u64::from(d[0]) | u64::from(d[1] & 0xff) << 32) << 8;
    let (grow, sort) = (d[1] >> 23 & 0xff, d[1] >> 31 == 1);
    // (nodes of 64 bytes, less one)
    let last = u64::from(d[2]) | u64::from(d[3] & 0x3ff) << 32;
    let mut regs = Vec::new();
    for a in addr {
        let (r, n) = vgpr(Some(*a))?;
        regs.extend(r..r + usize::from(n));
    }
    let wide = usize::from(name == "image_bvh64_intersect_ray");
    if regs.len() != 11 + wide {
        return Err("a node test's operands".to_owned());
    }
    let to = vgpr(Some(*data))?.0;
    let mut out = Vec::with_capacity(on.len());
    for &l in &on {
        let x = |k: usize| w.vreg(regs[k])[l];
        let f = |k: usize| flushed(f32::from_bits(x(k + 1 + wide)));
        let pointer = u64::from(x(0)) | if wide == 1 { u64::from(x(1)) << 32 } else { 0 };
        let three = |k: usize| [f(k), f(k + 1), f(k + 2)];
        let ray = Ray { extent: f(0), origin: three(1), direction: three(4), inverse: three(7) };
        // (a node past the structure's end reads as all ones)
        let node = (pointer >> 3 <= last).then(|| base + (pointer >> 3 << 6));
        out.push((
            l,
            match pointer & 7 {
                k @ 0..=3 => triangle(m, node, k, &ray, weights)?,
                k @ 4..=5 if node.is_some() => boxes(m, node.unwrap_or(0), k == 4, &ray, grow, sort)?,
                _ => [NONE; 4],
            },
        ));
    }
    note(|| {
        let one = |(l, r): &(usize, [u32; 4])| {
            let x: Vec<String> = regs.iter().map(|&k| format!("{:x}", w.vreg(k)[*l])).collect();
            format!("{l} {base:x} {} | {:x} {:x} {:x} {:x}\n", x.join(" "), r[0], r[1], r[2], r[3])
        };
        out.iter().map(one).collect()
    });
    for (l, r) in out {
        for (k, r) in r.into_iter().enumerate() {
            put(w, to + k, l, r);
        }
    }
    Ok(())
}

/// The four boxes of a node: a box is met where the ray enters it no later than it leaves it, the exit moved
/// `grow` singles further, and no later than the extent. An axis on which the ray's distances are no
/// numbers bounds nothing; a box with three such axes is missed. Sorted by five exchanges, each only
/// where the first entry is the greater; a slot without a child counts as missed.
fn boxes(m: &mut Machine, node: u64, halves: bool, ray: &Ray, grow: u32, sort: bool) -> R<[u32; 4]> {
    let (mut at, mut to) = ([f32::INFINITY; 4], [NONE; 4]);
    for c in 0..4usize {
        let child = m.mem.read(node + 4 * c as u64, 4)?;
        let mut b = [0f32; 6];
        for (k, b) in b.iter_mut().enumerate() {
            *b = if halves {
                match super::num::value(m.mem.read(node + (16 + 12 * c + 2 * k) as u64, 2)?.into(), super::num::F16, false) {
                    super::num::Num::Nan(_) => f32::NAN,
                    x => f32::from_bits(super::num::round(x, super::num::F32, 0, false) as u32),
                }
            } else {
                flushed(f32::from_bits(m.mem.read(node + (16 + 24 * c + 4 * k) as u64, 4)?))
            };
        }
        // (`max` and `min` pass over a NaN)
        let (mut near, mut far) = (f32::NAN, f32::NAN);
        for a in 0..3 {
            let by = |face: f32| mul(sub(face, ray.origin[a]), ray.inverse[a]);
            let (p, q) = (by(b[a]), by(b[a + 3]));
            let (enter, leave) = if ray.inverse[a] < 0.0 { (q, p) } else { (p, q) };
            (near, far) = (near.max(enter), far.min(leave));
        }
        let near = if near < 0.0 { 0.0 } else { near };
        if far >= 0.0 {
            far = f32::from_bits((far.abs().to_bits() + grow).min(f32::INFINITY.to_bits()));
        }
        if near <= far && near <= ray.extent && !ray.bad() && child != NONE {
            (at[c], to[c]) = (near, child);
        }
    }
    if sort {
        for (a, b) in [(0, 2), (1, 3), (0, 1), (2, 3), (1, 2)] {
            if at[a] > at[b] || is_other() && at[a] == at[b] && at[a] < f32::INFINITY {
                at.swap(a, b);
                to.swap(a, b);
            }
        }
    }
    Ok(to)
}

/// Triangle `k` of a node: distance, denominator and the two weights the node names (a miss: an infinity of the
/// denominator's sign in place of the distance), or with `weights` off its number and whether it is met.
/// The extent plays no part.
fn triangle(m: &mut Machine, node: Option<u64>, k: u64, ray: &Ray, weights: bool) -> R<[u32; 4]> {
    let (inf, one) = (f32::INFINITY.to_bits(), 1f32.to_bits());
    let Some(node) = node else { return Ok([inf, one, if weights { 0 } else { NONE }, 0]) };
    let ids = m.mem.read(node + 60, 4)?;
    let number = ids.wrapping_add(k as u32);
    if ray.bad() {
        return Ok([inf, one, if weights { 0 } else { NONE }, 0]);
    }
    let d = ray.direction;
    // (the first of the direction's largest parts)
    let z = (0..3).fold(0, |z, a| if d[a].abs() > d[z].abs() { a } else { z });
    let (x, y) = ((z + 1) % 3, (z + 2) % 3);
    // The corners from the origin, and moved along the ray into the plane through it.
    let (mut far, mut p) = ([0f32; 3], [[0f32; 2]; 3]);
    for c in 0..3 {
        let mut v = [0f32; 3];
        for (a, v) in v.iter_mut().enumerate() {
            let at = node + 12 * CORNERS[k as usize][c] + 4 * a as u64;
            *v = sub(flushed(f32::from_bits(m.mem.read(at, 4)?)), ray.origin[a]);
        }
        far[c] = v[z];
        p[c] = [x, y].map(|a| sub(mul(v[a], d[z]), mul(d[a], v[z])));
    }
    let cross = |a: usize, b: usize| sub(mul(p[a][0], p[b][1]), mul(p[a][1], p[b][0]));
    let u = [cross(2, 1), cross(0, 2), cross(1, 0)];
    let w = u.map(|u| mul(u, d[z]));
    let sum = |v: [f32; 3]| add(add(v[0], v[1]), v[2]);
    let den = sum(w);
    let t = sum([0, 1, 2].map(|c| mul(u[c], far[c])));
    let side = sign(den);
    // A weight of 0 is the ray through an edge: it is the triangle's if the edge's first corner lies on the
    // negative side (by y, then by x), or at 0 and the second on the positive one.
    let turn = side * sign(d[z]);
    let half = p.map(|p| if p[1] != 0.0 { sign(p[1]) * turn * sign(d[z]) } else { sign(p[0]) * turn });
    let edges = (0..3).all(|c| u[c] != 0.0 || { let (a, b) = (half[(c + 1) % 3], half[(c + 2) % 3]); a < 0 || a == 0 && b > 0 });
    let one_side = !(u.iter().any(|&u| u > 0.0) && u.iter().any(|&u| u < 0.0)) && !u.iter().any(|u| u.is_nan());
    let met = side != 0 && !t.is_nan() && one_side && sign(t) * side >= 0 && edges;
    // (a name of 3 gives the first corner's weight)
    let named = |n: u32| w[if n & 3 == 3 { 0 } else { n as usize & 3 }];
    let word = |x: f32| if x.is_nan() { 0xffc0_0000 } else if x == 0.0 { 0 } else { x.to_bits() };
    if !weights {
        return Ok(if met { [word(t), word(den), number, 1] } else { [inf, one, number, 0] });
    }
    let no = if den.is_nan() || den < 0.0 { f32::NEG_INFINITY } else { f32::INFINITY };
    let ids = ids >> (8 * k);
    Ok([if met { t } else { no }, den, named(ids), named(ids >> 2)].map(word))
}
