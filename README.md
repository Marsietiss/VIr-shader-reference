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

As a library: `reference::run(code, dispatch, memory)` runs a compute program on the memory you
give it; `run_from` starts a program of a graphics stage. `Run::open` names every rule the run
leaned on that neither the guide nor the chip settles. What the model does not know it refuses by
name; it does not guess.

## How right is it?

Byte for byte against a gfx1036 (the Radeon built into a Ryzen). One wrong bit in one lane makes
the whole case count as "differs", and the inputs are chosen to be nasty.

| Cases | Same | Differ | Refused | Of |
|---|---|---|---|---|
| `cases/basic`: first sweep of arithmetic, buffers, images | 255 | 21 | 0 | 276 |
| `cases/img`: filtering, sample places, channel selects | 17 | 140 | 0 | 157 |
| `cases/cmp`: `image_sample_c_lz` | 0 | 0 | 74 | 74 |
| `ops` (release download): every vector operation, with modifiers | 1013 | 33 | 10 | 1056 |
| `memory` (release download): buffers, atomics, group memory | 1456 | 0 | 0 | 1456 |

Known gaps, all being worked on:

- **Last digits** of `v_rcp`, `v_rsq`, `v_sqrt`, `v_log`, `v_exp`, `v_sin`, `v_cos` in 32 bits, and
  of `v_sin_f16`: the model gives the exactly rounded value, the chip sometimes a neighbour.
- **Image filtering**: the chip snaps the sample place to 1/256 of a texel, the model does not yet.
- **Channel selects** of some formats with fewer than four channels, and point samples right at a
  texel's edge.
- **Not there yet**: `image_sample_c_lz`, cube images, tiled, mipped and compressed images,
  `v_rcp_f64`, `v_rsq_f64`, `v_sqrt_f64`, `v_trig_preop_f64`.

The chip here is a close relative of other RDNA 2 parts, not each of them. A match is strong
evidence for them, not proof.

## Improve it

1. Pick a case that differs or is refused.
2. Change the rule in `src/reference`.
3. Run the cases again: the number that match must go up, and nothing that matched may break.

New cases are the most useful thing you can send, above all from other RDNA 2 cards. The scripts in
`chip/` make them: they run machine code on the chip through the HIP and comgr libraries of AMD's
Windows driver (Python with numpy; `igpu.py` is the runner, `alu3.py`, `alu4.py`, `mem2.py`,
`bufprobe.py`, `teximg.py` and `cmpprobe.py` write cases). They are work scripts, as they were used,
and `igpu.py` is set to gfx1036. The case format is described at the top of `src/cases.rs`.

Some comments mention a "console" or a "title": the model was first written to check translations
of console shaders. No game code or data is in this repository.

## Licence

- Everything except `src/gfx10`: **MIT** (`LICENSE`). Use it for anything, as long as you keep the
  notice that credits the VIr project.
- `src/gfx10`, the instruction decoder: **GPL-3.0-or-later** (`src/gfx10/LICENSE`), from
  [larp](https://github.com/larpcity/larp) and its contributors, with small changes.

The model needs a decoder, so a program built from this repository as it stands falls under the GPL
as a whole. With a decoder of your own in its place, only the MIT terms apply.
