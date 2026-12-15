//! Image instructions and node tests of the reference, on cases worked out by hand. Each family has
//! one planted fault: an input changed as a wrong rule would, which must give another answer.

use super::bvh::{other_order, slot_order};
use super::{Dispatch, Memory, Order, Run, run};

const END: u32 = 0xBF81_0000;

fn mov(d: u32, s: u32) -> u32 {
    0x7E00_0000 | d << 17 | 1 << 9 | s
}
fn vop2(op: u32, d: u32, a: u32, b: u32) -> u32 {
    op << 25 | d << 17 | b << 9 | a
}
/// An image instruction: opcode, components, dimension, unnormalised, then registers.
fn image(op: u32, dmask: u32, dim: u32, unorm: bool, data: u32, addr: u32, rsrc: u32, sampler: u32) -> [u32; 2] {
    [
        0xF000_0000 | (op & 0x7f) << 18 | op >> 7 | u32::from(unorm) << 12 | dmask << 8 | dim << 3,
        (sampler >> 2) << 21 | (rsrc >> 2) << 16 | data << 8 | addr,
    ]
}
const LOAD: u32 = 0;
const STORE: u32 = 8;
const SAMPLE_L: u32 = 0x24;
const SAMPLE_LZ: u32 = 0x27;
const GATHER_LZ: u32 = 0x47;

/// A linear image of `format` at `at` (its last two arguments: size, descriptor type).
fn descriptor(at: u64, format: u32, [w, h, d]: [u32; 3], kind: u32) -> [u32; 8] {
    let (w, h, d) = (w - 1, h - 1, d - 1);
    [(at >> 8) as u32, (at >> 40) as u32 | format << 20 | (w & 3) << 30, w >> 2 | h << 14 | 1 << 31, 0xFAC | kind << 28, d, 0, 0, 0]
}
const RGBA32F: u32 = 77;
const R32F: u32 = 22;
const D2: u32 = 9;

fn go(words: &[u32], threads: u32, sgprs: Vec<u32>, mem: &mut Memory) -> Result<Run, String> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let d = Dispatch {
        wave64: false,
        vgprs: 64,
        threads: [threads, 1, 1],
        sgprs,
        ids: 1,
        lds_bytes: 1024,
        float_mode: 0xC0,
        order: Order::Forward,
        limit: 1 << 20,
    };
    run(&code, &d, mem)
}

fn bytes(f: &[f32]) -> Vec<u8> {
    f.iter().flat_map(|f| f.to_le_bytes()).collect()
}
fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

/// An image of four rows of four: texel (x, y) is (x, y, 10 x + y, 1); row y begins at 256 y.
fn numbered() -> Vec<u8> {
    let mut m = vec![0u8; 1024];
    for y in 0..4usize {
        for x in 0..4usize {
            let t = bytes(&[x as f32, y as f32, (10 * x + y) as f32, 1.0]);
            m[256 * y + 16 * x..][..16].copy_from_slice(&t);
        }
    }
    m
}

/// Lane n loads texel (n & 3, n >> 2) of a 4 x `rows` view and stores it at the same place of a 4 x 8 one.
/// With `halves` the load takes its place from the halves of v3: the number shifted by it is y.
fn copied(rows: u32, halves: Option<u32>) -> Vec<f32> {
    let mut words = vec![vop2(0x1b, 1, 131, 0), vop2(0x16, 2, 130, 0)]; // v1 = v0 & 3, v2 = v0 >> 2
    if let Some(shift) = halves {
        words.extend([vop2(0x1a, 3, 128 + shift, 2), vop2(0x1c, 3, 256 + 3, 1)]); // v3 = v2 << shift | v1
        let [a, b] = image(LOAD, 15, 1, true, 4, 3, 0, 0);
        words.extend([a, b | 1 << 30]);
    } else {
        words.extend(image(LOAD, 15, 1, true, 4, 1, 0, 0));
    }
    words.extend(image(STORE, 15, 1, true, 4, 1, 8, 0));
    words.push(END);
    let mut s = descriptor(0x1_0000, RGBA32F, [4, rows, 1], D2).to_vec();
    s.extend(descriptor(0x2_0000, RGBA32F, [4, 8, 1], D2));
    let mut mem = Memory(vec![(0x1_0000, numbered()), (0x2_0000, vec![0xAA; 2048])]);
    go(&words, 32, s, &mut mem).expect("runs");
    floats(&mem.0[1].1)
}

#[test]
fn a_load_takes_its_texel_and_a_store_puts_it_there() {
    let got = copied(4, None);
    for y in 0..8usize {
        for x in 0..4usize {
            let want = if y < 4 { [x as f32, y as f32, (10 * x + y) as f32, 1.0] } else { [0.0; 4] };
            assert_eq!(got[64 * y + 4 * x..][..4], want, "texel {x} {y}");
        }
    }
    // The planted fault: a view of three rows leaves the fourth out.
    let planted = copied(3, None);
    assert!(planted != got && planted[192..196] == [0.0; 4]);
    // 16-bit places, and the planted fault: the upper half at another bit.
    assert_eq!(copied(4, Some(16)), got);
    assert_ne!(copied(4, Some(8)), got);
}

/// The component of one thread's sample at (u, v) of a 4 x 2 image of one float: 0 1 2 3 / 4 5 6 7.
fn sampled(op: u32, dmask: u32, at: [f32; 2], sampler: [u32; 4]) -> Vec<f32> {
    let mut texels = vec![0u8; 512];
    texels[..16].copy_from_slice(&bytes(&[0., 1., 2., 3.]));
    texels[256..272].copy_from_slice(&bytes(&[4., 5., 6., 7.]));
    let mut s = descriptor(0x1_0000, R32F, [4, 2, 1], D2).to_vec();
    s.extend(descriptor(0x2_0000, RGBA32F, [1, 1, 1], D2));
    s.extend(sampler);
    s.extend(at.map(f32::to_bits));
    let mut words = vec![mov(1, 20), mov(2, 21), mov(3, 128), mov(4, 128), mov(5, 128), mov(6, 128), mov(7, 128)];
    words.extend(image(op, dmask, 1, false, 4, 1, 0, 16));
    words.extend(image(STORE, 15, 1, true, 4, 6, 8, 0)); // (v6 and v7 are overwritten by four results)
    words.push(END);
    // The address of the store: v8 and v9, zero from the start.
    let at_store = words.len() - 2;
    words[at_store] = words[at_store] & !0xff | 8;
    let mut mem = Memory(vec![(0x1_0000, texels), (0x2_0000, vec![0; 256])]);
    go(&words, 1, s, &mut mem).expect("runs");
    floats(&mem.0[1].1[..16])
}

const LINEAR: u32 = 5 << 20;
const CLAMP: u32 = 2 | 2 << 3 | 2 << 6;

#[test]
fn a_filtered_sample_weighs_the_texels_beside_its_place() {
    let one = |at, clamp, filter| sampled(SAMPLE_LZ, 1, at, [clamp, 0, filter, 0])[0];
    // A texel's middle; half way to the next on each axis; a quarter.
    assert_eq!(one([0.125, 0.25], CLAMP, LINEAR), 0.0);
    assert_eq!(one([0.25, 0.25], CLAMP, LINEAR), 0.5);
    assert_eq!(one([0.25, 0.5], CLAMP, LINEAR), 2.5);
    assert_eq!(one([0.1875, 0.25], CLAMP, LINEAR), 0.25);
    // The left edge: held at texel 0, or half of texel 3; mirrored, texel 0 again.
    assert_eq!(one([0.0, 0.25], CLAMP, LINEAR), 0.0);
    assert_eq!(one([0.0, 0.25], 0, LINEAR), 1.5);
    assert_eq!(one([0.0, 0.25], 1 | 1 << 3, LINEAR), 0.0);
    // A point sample takes the texel it lies in. The planted fault: the linear filter there.
    assert_eq!(one([0.3, 0.75], CLAMP, 0), 5.0);
    assert!(one([0.3, 0.75], CLAMP, LINEAR) != 5.0);
}

/// `image_sample_l` with a point sampler at (u, v, layer, level) of two layers of 4 x 2 floats: x + 4 y + 10 layer.
fn layered(at: [f32; 4]) -> f32 {
    let mut texels = vec![0u8; 1024];
    for k in 0..4usize {
        let first = (4 * (k % 2) + 10 * (k / 2)) as f32;
        texels[256 * k..][..16].copy_from_slice(&bytes(&[first, first + 1.0, first + 2.0, first + 3.0]));
    }
    let mut s = descriptor(0x1_0000, R32F, [4, 2, 2], 13).to_vec();
    s.extend(descriptor(0x2_0000, RGBA32F, [1, 1, 1], D2));
    s.extend([CLAMP, 0, 0, 0]);
    s.extend(at.map(f32::to_bits));
    let mut words = vec![mov(1, 20), mov(2, 21), mov(3, 22), mov(4, 23), mov(6, 128), mov(7, 128), mov(8, 128)];
    words.extend(image(SAMPLE_L, 1, 5, false, 5, 1, 0, 16));
    words.extend(image(STORE, 15, 1, true, 5, 9, 8, 0)); // (v9 and v10, the place: zero from the start)
    words.push(END);
    let mut mem = Memory(vec![(0x1_0000, texels), (0x2_0000, vec![0; 256])]);
    go(&words, 1, s, &mut mem).expect("runs");
    floats(&mem.0[1].1[..16])[0]
}

#[test]
fn a_sample_of_an_array_takes_the_layer_named_and_the_one_level_there_is() {
    assert_eq!(layered([0.3, 0.75, 0.0, 0.0]), 5.0);
    assert_eq!(layered([0.3, 0.75, 1.0, 0.0]), 15.0);
    // The nearest layer, the last one for any beyond it, the only level whichever is asked for.
    assert_eq!(layered([0.3, 0.25, 0.4, 0.0]), 1.0);
    assert_eq!(layered([0.3, 0.25, 0.6, 0.0]), 11.0);
    assert_eq!(layered([0.3, 0.25, 7.0, 3.0]), 11.0);
    // The planted fault: the layer left out of the place.
    assert!(layered([0.3, 0.75, 1.0, 0.0]) != layered([0.3, 0.75, 0.0, 0.0]));
}

#[test]
fn a_gather_gives_the_four_texels_from_the_lower_left_on() {
    // Between texels 1, 2, 5 and 6: (1, 1), (2, 1), (2, 0), (1, 0).
    assert_eq!(sampled(GATHER_LZ, 1, [0.5, 0.5], [CLAMP, 0, LINEAR, 0]), [5., 6., 2., 1.]);
    // The planted fault: another corner.
    assert!(sampled(GATHER_LZ, 1, [0.25, 0.5], [CLAMP, 0, LINEAR, 0]) != [5., 6., 2., 1.]);
}

/// The size of an image 12 wide and 5 high, asked with a mask of `dmask` at `level`.
fn sized(dmask: u32, level: u32) -> (Vec<u32>, Run) {
    let mut words = vec![mov(1, 0x80 + level)];
    words.extend(image(0xE, dmask, 1, true, 2, 1, 0, 0));
    // (stores v2 and v3 through the second descriptor)
    words.extend(image(STORE, 3, 1, true, 2, 4, 8, 0));
    words.insert(0, mov(4, 0x80));
    words.insert(1, mov(5, 0x80));
    words.push(END);
    let mut sgprs = descriptor(0x1_0000, RGBA32F, [12, 5, 1], D2).to_vec();
    sgprs.extend(descriptor(0x2_0000, RGBA32F, [1, 1, 1], D2));
    let mut mem = Memory(vec![(0x1_0000, vec![0; 256 * 5]), (0x2_0000, vec![0; 256])]);
    let r = go(&words, 1, sgprs, &mut mem).expect("a run");
    (mem.0[1].1[..8].chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(), r)
}

#[test]
fn an_images_size_comes_in_whole_texels_by_the_mask() {
    let known = |r: &Run| !r.open.contains("the size of a level an image does not have");
    let (both, r) = sized(0b0011, 0);
    assert_eq!(both, [12, 5]);
    assert!(known(&r));
    // (height and levels: the mask's components in order)
    assert_eq!(sized(0b1010, 0).0, [5, 1]);
    assert!(!known(&sized(0b0011, 1).1));
}

#[test]
fn what_an_image_of_another_kind_is_gets_refused() {
    let load = |d: [u32; 8]| {
        let mut words = image(LOAD, 15, 1, true, 4, 1, 0, 0).to_vec();
        words.push(END);
        go(&words, 1, d.to_vec(), &mut Memory(vec![(0x1_0000, numbered())])).map(|_| ())
    };
    let good = descriptor(0x1_0000, RGBA32F, [4, 4, 1], D2);
    assert!(load(good).is_ok());
    for (word, bits) in [(3, 9 << 20), (3, 1 << 16), (6, 1 << 21), (3, 4 << 28)] {
        let mut d = good;
        d[word] |= bits;
        assert!(load(d).is_err(), "word {word} with {bits:#x}");
    }
}

const NODE: u64 = 0x1_0000;

/// What the node test gives for the ray (extent, origin, direction) and the pointer, over 256 bytes of nodes.
fn tested(wide: bool, kind: u32, ray: [f32; 7], node: &[u32], word1: u32) -> ([u32; 4], Run) {
    let inverse = [1.0 / ray[4], 1.0 / ray[5], 1.0 / ray[6]];
    // The 64-bit form's structure begins at 0, its pointer holds the address.
    let pointer = if wide { NODE >> 3 | u64::from(kind) } else { kind.into() };
    let mut s = vec![if wide { 0 } else { (NODE >> 8) as u32 }, word1, u32::MAX, 0x8900_03FF];
    s.push(pointer as u32);
    if wide {
        s.push((pointer >> 32) as u32);
    }
    s.extend(ray.iter().chain(&inverse).map(|f| f.to_bits()));
    let count = s.len() as u32 - 4;
    let mut words: Vec<u32> = (0..count).map(|k| mov(10 + k, 4 + k)).collect();
    let mut test = image(if wide { 0xe7 } else { 0xe6 }, 15, 0, true, 30, 10, 0, 0);
    test[0] |= 1 << 15;
    words.extend(test);
    words.push(mov(40, 128));
    for k in 0..4 {
        words.extend([0x36 << 26 | 0x0d << 18 | 4 * k, (30 + k) << 8 | 40]); // ds_write_b32
    }
    words.push(END);
    let mut held: Vec<u8> = node.iter().flat_map(|w| w.to_le_bytes()).collect();
    held.resize(256, 0);
    let r = go(&words, 1, s, &mut Memory(vec![(NODE, held)])).expect("runs");
    (std::array::from_fn(|k| u32::from_le_bytes(std::array::from_fn(|b| r.lds[4 * k + b]))), r)
}

/// A triangle node whose triangle 0 is these corners, with its weights' byte.
fn leaf(p: [[f32; 3]; 3], ids: u32) -> Vec<u32> {
    let mut n: Vec<u32> = p.iter().flatten().map(|f| f.to_bits()).collect();
    n.resize(15, 0);
    n.push(ids);
    n
}

#[test]
fn a_triangle_gives_its_distance_side_and_weights() {
    // Clockwise seen from the origin (y up, x right, z ahead), at z = 2. The ray goes through (0.25, 0): the
    // corners (0, 1), (1, -1), (-1, -1) weigh 1/2, 3/8 and 1/8 there.
    let p = [[0., 1., 2.], [1., -1., 2.], [-1., -1., 2.]];
    let ray = [100., 0., 0., 0., 0.125, 0., 1.];
    for wide in [false, true] {
        let ([t, den, i, j], _) = tested(wide, 0, ray, &leaf(p, 1 | 2 << 2), 1 << 31);
        let [t, den, i, j] = [t, den, i, j].map(f32::from_bits);
        assert!(den > 0.0);
        assert_eq!([t / den, i / den, j / den], [2.0, 0.375, 0.125]);
    }
    let quotients = |p, ids, ray| {
        let (r, run) = tested(false, 0, ray, &leaf(p, ids), 1 << 31);
        let [t, den, i, j] = r.map(f32::from_bits);
        ([t / den, i / den, j / den], den > 0.0, run)
    };
    // The other winding: the denominator's sign alone.
    let (q, front, _) = quotients([p[0], p[2], p[1]], 2 | 1 << 2, ray);
    assert!(!front && q == [2.0, 0.375, 0.125]);
    // The planted fault: the weights' corners changed over.
    assert_eq!(quotients(p, 2 | 1 << 2, ray).0, [2.0, 0.125, 0.375]);
    // Beside it; and from its own plane (distance 0, which the program's compare decides on).
    assert_eq!(tested(false, 0, [100., 0., 0., 0., 2., 0., 1.], &leaf(p, 9), 1 << 31).0, [0x7F80_0000, 0x3F80_0000, 0, 0]);
    let (q, front, run) = quotients(p, 9, [100., 0.25, 0., 2., 0.125, 0., 1.]);
    assert!(front && q[0] == 0.0);
    assert!(!run.open.contains("what a triangle behind the ray's origin returns"));
    // Behind the origin: marked. Through an edge: marked.
    assert!(quotients(p, 9, [100., 0.25, 0., 3., 0.125, 0., 1.]).2.open.contains("what a triangle behind the ray's origin returns"));
    let edge = quotients(p, 9, [100., 0., 0., 0., 0., -0.5, 1.]).2;
    assert!(edge.open.contains("a ray within a rounding of a triangle's edge"));
}

/// A box node (32-bit floats): children by pointer and box.
fn node(children: &[(u32, [f32; 6])]) -> Vec<u32> {
    let mut n = vec![u32::MAX; 4];
    for (k, c) in children.iter().enumerate() {
        n[k] = c.0;
    }
    for k in 0..4 {
        let b = children.get(k).map_or([f32::NAN; 6], |c| c.1);
        n.extend(b.map(f32::to_bits));
    }
    n
}

#[test]
fn boxes_come_nearest_first_and_within_the_extent() {
    let at = |z: f32| [-1., -1., z, 1., 1., z + 0.5];
    let n = node(&[(0x50, at(5.)), (0x10, at(1.)), (0x30, at(3.)), (0x20, [3., 3., 1., 4., 4., 2.])]);
    let ray = |extent| [extent, 0., 0., 0., 0.001, 0.001, 1.];
    let none = u32::MAX;
    for wide in [false, true] {
        assert_eq!(tested(wide, 5, ray(100.), &n, 1 << 31).0, [0x10, 0x30, 0x50, none]);
    }
    assert_eq!(tested(false, 5, ray(4.), &n, 1 << 31).0, [0x10, 0x30, none, none]);
    // The planted fault: no sorting asked for.
    assert_eq!(tested(false, 5, ray(100.), &n, 0).0, [0x50, 0x10, 0x30, none]);
    // Unsorted, a miss keeps its place; sorted, misses come last.
    let gap = node(&[(0x20, [3., 3., 1., 4., 4., 2.]), (0x50, at(5.)), (0x18, [3., 3., 1., 4., 4., 2.]), (0x10, at(1.))]);
    assert_eq!(tested(false, 5, ray(100.), &gap, 0).0, [none, 0x50, none, 0x10]);
    assert_eq!(tested(false, 5, ray(100.), &gap, 1 << 31).0, [0x10, 0x50, none, none]);
    // Two boxes entered at one distance: marked, and the other order on request.
    let twins = node(&[(0x50, at(5.)), (0x10, at(1.)), (0x18, at(1.))]);
    let (first, run) = tested(false, 5, ray(100.), &twins, 1 << 31);
    assert_eq!(first, [0x10, 0x18, 0x50, none]);
    assert!(run.open.iter().any(|o| o.starts_with("which of two boxes")));
    assert_eq!(other_order(|| tested(false, 5, ray(100.), &twins, 1 << 31).0), [0x18, 0x10, 0x50, none]);
    // Behind the origin: not met. Around it: met.
    let around = node(&[(0x50, at(-5.)), (0x10, [-1., -1., -1., 1., 1., 1.])]);
    assert_eq!(tested(false, 5, ray(100.), &around, 1 << 31).0, [0x10, none, none, none]);
    // Two around it: the one entered first, the last slot, the first slot.
    let within = |z: f32| [-1., -1., z, 1., 1., 1.];
    let both = node(&[(0x50, within(-1.)), (0x30, within(-3.)), (0x10, within(-2.))]);
    let t = || tested(false, 5, ray(100.), &both, 1 << 31).0;
    assert_eq!(t(), [0x30, 0x10, 0x50, none]);
    assert_eq!(other_order(t), [0x10, 0x30, 0x50, none]);
    assert_eq!(slot_order(t), [0x50, 0x30, 0x10, none]);
    // Switched off (a NaN first): not met, known. Inside out, or hit without a child: not met, marked.
    let off = |b, child| tested(false, 5, ray(100.), &node(&[(child, b), (0x10, at(1.))]), 1 << 31);
    let (met, run) = off([f32::NAN, -1., 0.5, 1., 1., 2.], none);
    assert!(met == [0x10, none, none, none] && run.open.is_empty());
    let (met, run) = off([1e30, 1e30, 1e30, -1e30, -1e30, -1e30], 0x50);
    assert!(met == [0x10, none, none, none] && run.open.iter().any(|o| o.starts_with("a box turned inside out")));
    let (met, run) = off(at(0.5), none);
    assert!(met == [0x10, none, none, none] && run.open.contains("a hit box without a child"));
    assert_eq!(other_order(|| off(at(0.5), none).0), [none, 0x10, none, none]);
    assert_eq!(other_order(|| off([1e30, 1e30, 1e30, -1e30, -1e30, -1e30], 0x50).0), [0x50, 0x10, none, none]);
}

#[test]
fn boxes_of_halves_read_as_their_values() {
    // One child: minimum (-1, -1, 2), maximum (1, 1, 3) as halves.
    let mut n = vec![0x10, u32::MAX, u32::MAX, u32::MAX, 0xBC00_BC00, 0x3C00_4000, 0x4200_3C00];
    n.resize(16, 0x7E00_7E00);
    let ray = [100., 0., 0., 0., 0.001, 0.001, 1.];
    assert_eq!(tested(false, 4, ray, &n, 1 << 31).0, [0x10, u32::MAX, u32::MAX, u32::MAX]);
    n[4] = 0xBC00_3800; // (the planted fault: a minimum x of 0.5, beside the ray)
    assert_eq!(tested(false, 4, ray, &n, 1 << 31).0, [u32::MAX; 4]);
}
