//! The ray-tracing node test: one ray against one node, `image_bvh_intersect_ray` and
//! `image_bvh64_intersect_ray`.
//!
//! Written from the public descriptions of the instruction and its nodes, by another way than the
//! translator's lowering (`emit/intersect.rs`, sheared singles): boxes and triangles are worked out in
//! doubles, triangles by volumes. So the two agree where the ray clearly meets or misses, and
//! what lies within a rounding of an edge, or what the descriptions leave open, is marked.
//!
//! What they leave open and a walk can show is the order of two boxes entered at one distance.
//! [`other_order`] answers it the other way: a result that changes with it is not the model's to give.

use super::run::{Machine, R, Wave};
use super::vector::{put, vgpr};
use crate::gfx10::{Fields, Operand};

thread_local! {
    static ANSWER: std::cell::Cell<Answer> = const { std::cell::Cell::new(Answer::First) };
}

/// What a node test answers where the descriptions leave it open.
#[derive(Clone, Copy, PartialEq)]
enum Answer {
    /// Boxes by where their own planes are entered, behind the origin too; at one distance by slot.
    First,
    /// Boxes around the origin entered at 0; at one distance the last slot first.
    Other,
    /// Boxes around the origin entered at 0; at one distance by slot.
    Clamped,
}

fn answering<T>(answer: Answer, f: impl FnOnce() -> T) -> T {
    let was = ANSWER.replace(answer);
    let out = f();
    ANSWER.set(was);
    out
}

/// Whether [`other_order`] runs: what else the descriptions leave open takes its second answer too.
pub(super) fn is_other() -> bool {
    ANSWER.get() == Answer::Other
}

/// Runs `f` with boxes entered at one distance (or both from within) returned in the other order.
pub fn other_order<T>(f: impl FnOnce() -> T) -> T {
    answering(Answer::Other, f)
}

/// Runs `f` with the boxes a ray begins in returned by slot, whichever it entered first.
pub fn slot_order<T>(f: impl FnOnce() -> T) -> T {
    answering(Answer::Clamped, f)
}

const NONE: u32 = u32::MAX;
/// The node's vertices of triangles 0 to 3.
const CORNERS: [[usize; 3]; 4] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]];

type V3 = [f64; 3];

struct Ray {
    extent: f64,
    origin: V3,
    direction: V3,
    inverse: V3,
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
    if d[3] >> 24 & 1 == 0 {
        return Err("a structure that returns triangle numbers".to_owned());
    }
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
        let f = |k: usize| f64::from(f32::from_bits(x(k + 1 + wide)));
        let pointer = u64::from(x(0)) | if wide == 1 { u64::from(x(1)) << 32 } else { 0 };
        let three = |k: usize| [f(k), f(k + 1), f(k + 2)];
        let ray = Ray { extent: f(0), origin: three(1), direction: three(4), inverse: three(7) };
        if pointer >> 3 > last {
            return Err(format!("a node past the structure's end: {pointer:#x}"));
        }
        let node = base + (pointer >> 3 << 6);
        out.push((
            l,
            match pointer & 7 {
                k @ 0..=3 => triangle(m, node, k as usize, &ray)?,
                4 => boxes(m, node, true, &ray, grow, sort)?,
                5 => boxes(m, node, false, &ray, grow, sort)?,
                // (a walk tests every lane's node and drops what an instance's gives: two answers, so that a
                // result that leans on one is seen)
                _ => {
                    m.open.insert("what the test of a node that is no box and no triangle gives");
                    [if ANSWER.get() == Answer::Other { 0x7FC0_1234 } else { 0x0000_5A5A }; 4]
                }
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

/// `LARP_REF_BOX=console`: the box test as the console's own node test has it, in place of the
/// answers above (read once).
fn console_rule() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_REF_BOX").is_ok_and(|v| v == "console"))
}

/// The console's box test, in singles: a box turned inside out on an axis is missed; each axis
/// with a direction of 0 holds the origin between its faces or misses; the others narrow
/// [0, extent] by the entry and exit of their slab (minimum and maximum as "the second if it is
/// less / greater, else the first"), and a box is missed as soon as its exit lies before its entry.
/// A box is met where that entry lies within the extent: its pointer stays, the others become
/// "none" (a slot without a child is tested like the others). Sorted by five exchanges,
/// (0,2) (1,3) (0,1) (2,3) (1,2), each only where the first entry is greater. Boxes of halves are
/// held within the largest single.
fn console_boxes(m: &mut Machine, node: u64, halves: bool, ray: &Ray, grow: u32, sort: bool) -> R<[u32; 4]> {
    let s = |x: f64| x as f32;
    let (extent, origin, direction, inverse) = (s(ray.extent), ray.origin.map(s), ray.direction.map(s), ray.inverse.map(s));
    let less = |a: f32, b: f32| if b < a { b } else { a };
    let more = |a: f32, b: f32| if a < b { b } else { a };
    if grow != 0 {
        m.open.insert("boxes widened by the structure's descriptor");
    }
    let miss = f32::INFINITY;
    let (mut at, mut to) = ([miss; 4], [NONE; 4]);
    for c in 0..4u64 {
        to[c as usize] = m.mem.read(node + 4 * c, 4)?;
        let mut b = [0f32; 6];
        for (k, b) in (0u64..).zip(&mut b) {
            *b = if halves {
                let h = m.mem.read(node + 16 + 12 * c + 2 * k, 2)?;
                match super::num::value(h.into(), super::num::F16, false) {
                    super::num::Num::Nan(_) => {
                        m.open.insert("a box of halves with a NaN");
                        f32::NAN
                    }
                    x => f32::from_bits(super::num::round(x, super::num::F32, 0, false) as u32).clamp(-f32::MAX, f32::MAX),
                }
            } else {
                f32::from_bits(m.mem.read(node + 16 + 24 * c + 4 * k, 4)?)
            };
        }
        at[c as usize] = 'test: {
            if (0..3).any(|a| b[a] > b[a + 3]) {
                break 'test miss;
            }
            let (mut near, mut far) = (0f32, extent);
            for a in 0..3 {
                if direction[a] == 0.0 {
                    if origin[a] < b[a] || origin[a] > b[a + 3] {
                        break 'test miss;
                    }
                } else {
                    let (p, q) = ((b[a] - origin[a]) * inverse[a], (b[a + 3] - origin[a]) * inverse[a]);
                    if p.is_nan() || q.is_nan() {
                        m.open.insert("a ray in the plane of a box's face");
                    }
                    near = more(near, less(p, q));
                    far = less(far, more(p, q));
                    if far < near {
                        break 'test miss;
                    }
                }
            }
            near
        };
        if !(at[c as usize] <= extent) {
            to[c as usize] = NONE;
        }
    }
    if sort {
        for (a, b) in [(0, 2), (1, 3), (0, 1), (2, 3), (1, 2)] {
            if at[a] > at[b] {
                at.swap(a, b);
                to.swap(a, b);
            }
        }
    }
    Ok(to)
}

fn boxes(m: &mut Machine, node: u64, halves: bool, ray: &Ray, grow: u32, sort: bool) -> R<[u32; 4]> {
    if console_rule() {
        return console_boxes(m, node, halves, ray, grow, sort);
    }
    let other = ANSWER.get() == Answer::Other;
    let mut met: Vec<(f64, u32)> = Vec::new();
    let mut own = [NONE; 4];
    for c in 0..4u64 {
        let child = m.mem.read(node + 4 * c, 4)?;
        let mut b = [0f64; 6];
        for (k, b) in (0u64..).zip(&mut b) {
            *b = if halves {
                let h = m.mem.read(node + 16 + 12 * c + 2 * k, 2)?;
                match super::num::value(h.into(), super::num::F16, false) {
                    super::num::Num::Nan(_) => f64::NAN,
                    x => f64::from(f32::from_bits(super::num::round(x, super::num::F32, 0, false) as u32)),
                }
            } else {
                f64::from(f32::from_bits(m.mem.read(node + 16 + 24 * c + 4 * k, 4)?))
            };
        }
        // (unsorted, a slot without a child answers "none" whether its box is hit or not)
        if b[0].is_nan() || child == NONE && !sort {
            continue;
        }
        if b.iter().any(|v| v.is_nan()) || (0..3).any(|a| b[a] > b[a + 3]) {
            m.open.insert("a box turned inside out, or with a NaN past its first number");
            // (the other answer: each axis between its two faces, whichever comes first)
            if !other {
                continue;
            }
        }
        let (mut enter, mut leave) = (f64::NEG_INFINITY, f64::INFINITY);
        for a in 0..3 {
            let (p, q) = ((b[a] - ray.origin[a]) * ray.inverse[a], (b[a + 3] - ray.origin[a]) * ray.inverse[a]);
            if p.is_nan() || q.is_nan() {
                m.open.insert("a ray in the plane of a box's face");
            }
            // (a NaN bounds nothing)
            let (near, far) = if p.is_nan() || q.is_nan() { (f64::NEG_INFINITY, f64::INFINITY) } else { (p.min(q), p.max(q)) };
            (enter, leave) = (enter.max(near), leave.min(far));
        }
        // The descriptor may widen boxes by units in the last place of their far side.
        let slack = leave.abs() * f64::from(grow + 4) * 2f64.powi(-23);
        let by = leave - enter.max(0.0);
        if by.abs() <= slack && by != 0.0 {
            m.open.insert("a ray within a rounding of a box's edge");
        }
        if (enter - ray.extent).abs() <= enter.abs() * 2f64.powi(-22) {
            m.open.insert("a box entered at the ray's extent");
        }
        if by >= -slack && leave >= 0.0 && enter < ray.extent {
            if child == NONE {
                // (the other answer: "none" among the hits, at its distance)
                m.open.insert("a hit box without a child");
                if !other {
                    continue;
                }
            }
            met.push((enter, child));
            own[c as usize] = child;
        }
    }
    // (unsorted, a box's result stays in its own place, a miss between two hits too)
    if !sort {
        return Ok(own);
    }
    if met.iter().enumerate().any(|(i, a)| met[..i].iter().any(|b| a.0 == b.0 || a.0 < 0.0 && b.0 < 0.0)) {
        m.open.insert("which of two boxes entered at one distance, or from within both, comes first");
    }
    if other {
        met.reverse();
    }
    if ANSWER.get() != Answer::First {
        met.iter_mut().for_each(|b| b.0 = b.0.max(0.0));
    }
    met.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out = [NONE; 4];
    for (o, b) in out.iter_mut().zip(met) {
        *o = b.1;
    }
    Ok(out)
}

fn triangle(m: &mut Machine, node: u64, k: usize, ray: &Ray) -> R<[u32; 4]> {
    let ids = m.mem.read(node + 60, 4)? >> (8 * k);
    // Which corner the first weight belongs to, which the second, and the one left.
    let (i, j) = ((ids & 3) as usize, (ids >> 2 & 3) as usize);
    if i == j || i == 3 || j == 3 {
        return Err(format!("a triangle whose weights name corners {i} and {j}"));
    }
    let mut p = [[0f64; 3]; 3];
    for (p, c) in p.iter_mut().zip([3 - i - j, i, j]) {
        for (x, v) in p.iter_mut().enumerate() {
            let at = node + 12 * CORNERS[k][c] as u64 + 4 * x as u64;
            *v = f64::from(f32::from_bits(m.mem.read(at, 4)?)) - ray.origin[x];
        }
    }
    let miss = [f32::INFINITY.to_bits(), 1f32.to_bits(), 0, 0];
    let cross = |a: V3, b: V3| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let dot = |a: V3, b: V3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let size = |a: V3| dot(a, a).sqrt();
    let [a, b, c] = p;
    // Volumes of the ray's direction with the far edges: positive all three for a triangle that
    // runs clockwise seen from the origin, in coordinates of the left hand.
    let volume = |q: V3, r: V3| {
        let n = cross(q, r);
        (dot(ray.direction, n), size(ray.direction) * size(q) * size(r) * 2f64.powi(-20))
    };
    let v = [volume(c, b), volume(a, c), volume(b, a)];
    if v.iter().any(|v| v.0.is_nan()) {
        return Ok(miss);
    }
    if v.iter().any(|v| v.0.abs() <= v.1) {
        m.open.insert("a ray within a rounding of a triangle's edge");
    }
    let ahead = v.iter().all(|v| v.0 >= 0.0);
    let behind = v.iter().all(|v| v.0 <= 0.0);
    let whole = v[0].0 + v[1].0 + v[2].0;
    if !(ahead || behind) || whole == 0.0 {
        return Ok(miss);
    }
    let t = v[0].0 * dot(a, ray.direction) + v[1].0 * dot(b, ray.direction) + v[2].0 * dot(c, ray.direction);
    let t = t / dot(ray.direction, ray.direction);
    if t != 0.0 && (t > 0.0) != (whole > 0.0) {
        m.open.insert("what a triangle behind the ray's origin returns");
    }
    // (only the quotients and the sign are described; the scale is the direction's largest part)
    m.open.insert("the scale of a triangle's denominator");
    let scale = ray.direction.iter().fold(0f64, |m, x| m.max(x.abs()));
    // The side is the stored corners' order, whichever of them the weights are asked for.
    let turned = j != (i + 1) % 3;
    if turned {
        m.open.insert("the side of a triangle whose weights are named against its corners' order");
    }
    let scale = if turned { -scale } else { scale };
    Ok([t, whole, v[1].0, v[2].0].map(|x| ((x / scale) as f32).to_bits()))
}
