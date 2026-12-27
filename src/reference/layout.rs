//! Where an image's texels lie: rows, and the tilings whose places do not hang on how many memory pipes a
//! chip has, with mip levels, array layers and depth. An element is a texel, or a block of 4 x 4 texels of a
//! block-compressed format.
//!
//! The rules are those of AMD's address library (Mesa, `src/amd/addrlib`: `ComputeSurfaceInfoMacroTiled`,
//! `ComputeThinBlockDimension`, `ComputeThickBlockDimension`, `GetMipTailDim`, `GetMaxNumMipsInTail`,
//! `HwlComputeSurfaceInfoLinear`; the bit orders of `gfx10SwizzlePattern.h`, the `RBPLUS` ones), and gfx1036
//! reads its texels there (chip/viewcases.py). That library carries this notice:
//!
//! Copyright (C) 2007-2026 Advanced Micro Devices, Inc. All rights reserved.
//! SPDX-License-Identifier: MIT (the text: `LICENSE-AMD`)

use super::run::R;

/// The order of the coordinates' bits in the 256 bytes of a small tile, from the address's lowest bit on, by
/// the logarithm of the element's bytes (`--`: inside an element). Standard, display, and solid (3-D).
const SMALL: [[&[u8; 16]; 5]; 3] = [
    [b"x0x1x2x3y0y1y2y3", b"--x0x1x2y0y1y2x3", b"----x0x1y0y1y2x2", b"------x0y0y1x1x2", b"--------y0y1x0x1"],
    [b"x0x1x2y1y0y2x3y3", b"--x0x1x2y0y1y2x3", b"----x0x1y0y1x2y2", b"------x0y0x1x2y1", b"--------x0y0x1y1"],
    [b"x0x1z0y0z1y1x2z2", b"--x0z0y0z1y1x1z2", b"----x0y0z0y1x1z1", b"------x0z0y0x1z1", b"--------z0y0x0z1"],
];

/// A level: where its first block lies in a layer, its rows' elements (their bytes in an image of rows), and its place inside the block the
/// small levels share.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Level {
    offset: u64,
    pitch: u64,
    rows: u64,
    within: [u32; 2],
}

/// An image's layout.
#[derive(Debug)]
pub(super) struct Layout {
    element: u32,
    /// The bytes of a block as a logarithm; 0: rows.
    log2: u32,
    /// The bit order: for each address bit an axis and the bit of its coordinate.
    order: Vec<Option<(usize, u32)>>,
    /// A block's elements on each axis.
    block: [u32; 3],
    levels: Vec<Level>,
    /// The bytes of a layer with all its levels (of a solid block: of a slab of blocks).
    layer: u64,
}

impl Layout {
    /// `size`: the largest level's elements and depth; `levels`: all the image has; `solid`: a 3-D image.
    pub fn new(mode: u32, element: u32, size: [u32; 3], levels: u32, solid: bool) -> R<Layout> {
        let (log2, order) = match mode {
            0 => (0, 0),
            1 | 5 | 9 => (4 + 4 * mode.div_ceil(4), 0),
            2 | 6 | 10 => (4 + 4 * mode.div_ceil(4), 1),
            // (4, 8 and the rest above 10 hang on the pipes, or are not this family's)
            m => return Err(format!("an image of tiling {m}")),
        };
        // (3-D images have the standard order in solid blocks alone)
        if solid && log2 != 0 && (order == 1 || log2 == 8) {
            return Err(format!("a 3-D image of tiling {mode}"));
        }
        let e = element.trailing_zeros();
        // (a level's size for its place is rounded up, for its reading down)
        let of = |i: u32| [size[0].div_ceil(1 << i), size[1].div_ceil(1 << i)];
        if log2 == 0 {
            let (mut list, mut offset) = (Vec::new(), 0);
            for i in (0..levels).rev() {
                let [w, h] = of(i).map(u64::from);
                let pitch = (w * u64::from(element)).next_multiple_of(256);
                list.push(Level { offset, pitch, rows: h, within: [0; 2] });
                offset += pitch * h;
            }
            list.reverse();
            return Ok(Layout { element, log2, order: Vec::new(), block: [1; 3], levels: list, layer: offset });
        }
        if !element.is_power_of_two() {
            return Err(format!("an image of tiling {mode} with {element} bytes a texel"));
        }
        let small = SMALL[if solid { 2 } else { order }][e as usize];
        let mut order: Vec<Option<(usize, u32)>> = small.chunks(2).map(|c| Some((usize::from(c[0].checked_sub(b'x')?), u32::from(c[1] - b'0')))).collect();
        for k in 0..log2 as usize - 8 {
            let axis = if solid { [1, 0, 2][k % 3] } else { [1, 0][k % 2] };
            let bit = order.iter().flatten().filter(|o| o.0 == axis).count() as u32;
            order.push(Some((axis, bit)));
        }
        let block = [0, 1, 2].map(|a| 1 << order.iter().flatten().filter(|o| o.0 == a).count());
        let step = |a: usize| 1u32 << order[..8].iter().flatten().filter(|o| o.0 == a).count();
        let whole = |i: u32| {
            let [w, h] = of(i);
            (u64::from(w.next_multiple_of(block[0])), u64::from(h.next_multiple_of(block[1])))
        };
        let slab = u64::from(element) * u64::from(block[2]);
        // The first level that shares a block with all smaller ones: half a block, and not too many of them.
        let mut most = block;
        most[match (solid, log2 % 3) {
            (false, _) | (true, 1) => 0,
            (true, 0) => 1,
            _ => 2,
        }] /= 2;
        let deep = if solid { log2 - (log2 - 8) / 3 } else { log2 };
        let many = match deep {
            8 => 0,
            9..=11 => 1 + (1 << (deep - 9)),
            _ => deep - 4,
        };
        let shared = if levels == 1 { 1 } else { (0..levels).find(|&i| of(i)[0] <= most[0] && of(i)[1] <= most[1] && levels - i <= many).unwrap_or(levels) };
        let mut offset = if shared < levels { 1u64 << log2 } else { 0 };
        let mut list = Vec::new();
        for i in (0..shared).rev() {
            let (pitch, rows) = whole(i);
            list.push(Level { offset, pitch, rows, within: [0; 2] });
            offset += pitch * rows * slab;
        }
        list.reverse();
        for i in shared..levels {
            let m = many - 1 - (i - shared);
            let from = if m > 6 { 16u32 << m } else { m << 8 };
            // (the bytes' bits from the ninth on: y, x, y, x ..)
            let every = |first: u32| (0..6).map(|b| (from >> (first + 2 * b) & 1) << b).sum::<u32>();
            list.push(Level { offset: 0, pitch: 0, rows: 0, within: [every(9) * step(0), every(8) * step(1)] });
        }
        Ok(Layout { element, log2, order, block, levels: list, layer: offset })
    }

    /// The bytes from the image's first one to an element of a level, at x, y and the layer or depth.
    pub fn place(&self, level: u32, at: [u32; 3]) -> u64 {
        let l = self.levels[level as usize];
        if self.log2 == 0 {
            return u64::from(at[2]) * self.layer + l.offset + u64::from(at[1]) * l.pitch + u64::from(at[0]) * u64::from(self.element);
        }
        let at = [at[0] + l.within[0], at[1] + l.within[1], at[2]];
        let block: [u64; 3] = std::array::from_fn(|k| u64::from(at[k] / self.block[k]));
        let wide = l.pitch / u64::from(self.block[0]);
        let inside: u64 = self.order.iter().enumerate().filter_map(|(bit, o)| o.map(|(a, k)| u64::from(at[a] >> k & 1) << bit)).sum();
        block[2] * self.layer + l.offset + (block[1] * wide + block[0] << self.log2) + inside
    }
}

/// Where each level begins, by the address library's own arithmetic on two images of 32 bits a texel.
#[test]
fn levels_begin_where_the_library_puts_them() {
    let begins = |l: &Layout, n: u32| (0..n).map(|i| l.place(i, [0; 3])).collect::<Vec<_>>();
    // 256 x 256, 64 KB: two levels of whole blocks, the other seven in one
    let big = Layout::new(9, 4, [256, 256, 1], 9, false).unwrap();
    assert_eq!(begins(&big, 9), [0x20000, 0x10000, 0x8000, 0x4000, 0x2000, 0x1000, 0x800, 0x600, 0x500]);
    // 100 x 60, 4 KB
    let odd = Layout::new(5, 4, [100, 60, 1], 7, false).unwrap();
    assert_eq!(begins(&odd, 7), [0x4000, 0x2000, 0x1000, 0x800, 0x600, 0x500, 0x400]);
    // one level alone is never put where the shared ones are; rows go smallest first too, on 256 bytes each
    assert_eq!(Layout::new(5, 4, [12, 7, 1], 1, false).unwrap().place(0, [0; 3]), 0);
    let rows = Layout::new(0, 4, [100, 60, 1], 7, false).unwrap();
    assert_eq!(begins(&rows, 7)[4..], [3 * 256, 256, 0]);
    assert_ne!(begins(&rows, 7)[0], 0, "planted: the largest level first must differ");
}

/// Every element of a block has a place of its own, and the place's bits are the coordinates' in AMD's order.
#[test]
fn a_block_holds_each_of_its_elements_once() {
    for (mode, solid) in [(1, false), (5, false), (9, false), (2, false), (6, false), (10, false), (5, true), (9, true)] {
        for element in [1, 2, 4, 8, 16] {
            let l = Layout::new(mode, element, [1; 3], 1, solid).unwrap();
            let mut seen = vec![false; (1 << l.log2) / element as usize];
            for z in 0..l.block[2] {
                for y in 0..l.block[1] {
                    for x in 0..l.block[0] {
                        let at = l.place(0, [x, y, z]) as usize;
                        assert!(at % element as usize == 0 && !std::mem::replace(&mut seen[at / element as usize], true), "tiling {mode}, {element} bytes");
                    }
                }
            }
            assert!(seen.into_iter().all(|s| s));
        }
    }
    // the two orders part at 8-bit texels in the fourth address bit
    let of = |mode| Layout::new(mode, 1, [16, 16, 1], 1, false).unwrap().place(0, [0, 2, 0]);
    assert_eq!((of(5), of(6)), (0x20, 0x08));
    assert!([3, 4, 7, 8, 11, 17, 18, 21, 24, 27, 31].iter().all(|&m| Layout::new(m, 4, [8, 8, 1], 1, false).is_err()), "the pipes' tilings are not known");
}
