# VIr shader reference

Runs RDNA 2 (GFX10.3) shader machine code on the CPU, instruction by instruction, and checks the
result against what a real RDNA 2 chip wrote. Use it to find out whether a shader translator, an
emulator or a compiler is right, without the original hardware.

It comes from [VIr](https://github.com/Marsietiss/VIr), where it has found real translation faults.

## Use

```
cargo run --release -- cases               # every case that is in this repository
cargo run --release -- cases --only sqrt   # only files with this text in their name
cargo run --release -- cases --strict      # exit code 1 if anything differs
```

```
cargo run --release -- show some.case               # runs one and prints all its memory and exports
cargo run --release -- text code.bin [wave32]       # the program as AMD's assembler writes it
```

As a library: `reference::run(code, dispatch, memory)` runs a compute program on the memory you
give it; `run_from` starts a program of a graphics stage. `Run::open` names every rule the run
leaned on that neither the guide nor the chip settles. What the model does not know it refuses by
name; it does not guess.

## How right is it?

Byte for byte against a gfx1036 (the Radeon built into a Ryzen). One wrong bit in one lane makes
the whole case count as "differs", and the inputs are chosen to be nasty.

| Cases | Same | Differ | Refused | Of |
|---|---|---|---|---|
| `cases/basic`: first sweep of arithmetic, buffers, images | 276 | 0 | 0 | 276 |
| `cases/img`: filtering, blends, sample places, channel selects | 165 | 0 | 0 | 165 |
| `cases/cmp`: `image_sample_c_lz` | 74 | 0 | 0 | 74 |
| `cases/cube`: cube images, faces, edges and corners | 30 | 0 | 0 | 30 |
| `cases/atomics`: image atomics within one wave | 40 | 0 | 0 | 40 |
| `cases/nan`: NaN and denormal point samples of small floats | 14 | 0 | 0 | 14 |
| `cases/lod`: `image_get_lod`, the level a sample asks for | 103 | 0 | 0 | 103 |
| `cases/view`: mip levels, tilings, array views, sRGB, shared exponents, BC1 to BC7 and their filters | 188 | 3 | 0 | 191 |
| `ops` (release download): every vector operation, with modifiers | 1056 | 0 | 0 | 1056 |
| `memory` (release download): buffers, atomics, group memory | 1489 | 0 | 0 | 1489 |
| `rays` (release download): ray-box and ray-triangle tests, 32 and 64 bit | 130 | 0 | 0 | 130 |
| `scalar` (release download): scalar operations and mode registers | 334 | 0 | 0 | 334 |
| `ops-more` (release download): more vector operations, wave64, interpolation | 1487 | 0 | 0 | 1487 |
| `images-more` (release download): every sample and gather form, stores, sizes, odd coordinates | 826 | 0 | 0 | 826 |

The release download is `more-cases-0.2.0.tar.gz` (release v0.2.0); unpack it next to `cases`.
As a control, 16 cases with a planted wrong value are all reported as different, and so are 16 planted wrong rules of
the image part by `cases/view`.

Still open:

- **Filters of sRGB formats, the alpha channel** (the 3 cases above): 4 lanes in 100 of a single texel under a weight are off in the last
  places, by 2^-30 at the most. Runs that use one say so (`open`).
- **Refused by name**: tilings that depend on a chip's memory pipes (the `_X` and `_T` ones), anisotropic
  filters where slopes choose the level, compare samples of cube images, minimum and maximum filters, border colours
  from a table, colour compression, several samples a texel, partial residency, stores to sRGB and shared-exponent formats.

What the chip does and the model now does too: which level a sample reads and what lies between two, where a texel lies
in rows and in the 256 B, 4 KB and 64 KB tilings, the rounding of every block-compressed format, the sample place snapped to 1/256 of a texel (ties
to even), linear filters of 1-D to 3-D and cube images (by the chip's passes), compare samples (not of cubes),
gathers, stores, image atomics within a wave, NaN and denormal point samples, ray-box and
ray-triangle tests, scalar operations and mode registers, interpolation, and `v_rcp`, `v_rsq`,
`v_sqrt`, `v_exp`, `v_log`, `v_sin`, `v_cos` in 16, 32 and 64 bits plus `v_trig_preop_f64`, bit
for bit: one formula and a table row per input segment (`src/reference/table.rs`).

The answers don't depend on the computer it runs on: what is not a number gets the chip's sign on ARM too
(found by Gear on an Apple M5 Max; x86 had given the chip's sign by itself).

The chip here is a close relative of other RDNA 2 parts, not each of them. A match is strong
evidence for them, not proof.

## Improve it

1. Pick a case that differs or is refused.
2. Change the rule in `src/reference`.
3. Run the cases again: the number that match must go up, and nothing that matched may break.

New cases are the most useful thing you can send, above all from other RDNA 2 cards. The scripts in
`chip/` make them: they run machine code on the chip through the HIP and comgr libraries of AMD's
Windows driver (Python with numpy; `igpu.py` is the runner, `alu3.py`, `alu4.py`, `mem2.py`,
`bufprobe.py`, `teximg.py`, `cmpprobe.py` and `viewcases.py` write cases). They are work scripts, as they were used,
and `igpu.py` is set to gfx1036. The case format is described at the top of `src/cases.rs`.

Some comments mention a "console" or a "title": the model was first written to check translations
of console shaders. No game code or data is in this repository.

## Licence

- Everything except `src/gfx10`: **MIT** (`LICENSE`). Use it for anything, as long as you keep the
  notice that credits the VIr project.
- The rules of `src/reference/layout.rs` follow AMD's address library in Mesa, MIT too, with AMD's notice (`LICENSE-AMD`).
- The tables of BC6H and BC7 in `src/reference/block.rs` come from bcdec by Sergii "iOrange" Kudlai, public domain (Unlicense).
- `src/gfx10`, the instruction decoder: **GPL-3.0-or-later** (`src/gfx10/LICENSE`), from
  [larp](https://github.com/larpcity/larp) and its contributors, with small changes.

The model needs a decoder, so a program built from this repository as it stands falls under the GPL
as a whole. With a decoder of your own in its place, only the MIT terms apply.
