"""The cases of cases/view: where texels lie (place), which levels a sample takes (levels), the formats images alone
have (formats, blocks), views of arrays and what lies outside. Run: python -E -P viewcases.py [batch ..]; VIEW_CASES
names the folder. Which tilings: rows (0), 256 B, 4 KB and 64 KB, standard (1, 5, 9) and display (2, 6, 10)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import viewprobe as V
from viewprobe import Fill, op, run, ssharp, tsharp

rng = np.random.default_rng(0x71e)
TILINGS = (0, 1, 5, 9, 2, 6, 10)
WHOLE = {1: 5, 2: 11, 4: 20, 8: 62, 16: 75}  # a whole-number format of so many bytes


def levels_of(*size):
    return int(max(size)).bit_length()


def size_of(w, h, d, e, n):
    """Bytes that hold it for sure: a block more on each side, three times the first level."""
    return min(V.SIZE, 3 * (w + 256) * (h + 256) * e * (d + 16))


def texels(n, size, levels, solid=False, over=0.05):
    """Random places in random levels, a few of them outside."""
    lv = rng.integers(0, levels, n)
    c = [rng.integers(0, 1 << 30, n) % np.maximum(1, s >> (lv if k < 2 or solid else 0)) for k, s in enumerate(size)]
    out = rng.random(n) < over
    c[0] = np.where(out, c[0] + size[0], c[0])
    return c, lv


def place():
    for mode in TILINGS:
        for e, f in WHOLE.items():
            for w, h in ((37, 21), (300, 130)):
                n = levels_of(w, h); c, lv = texels(512, (w, h), n)
                im = Fill(min(2 << 20, 2 * (w + 256) * (h + 256) * e), mode * 16 + e)
                run(f"place-2d-m{mode}-b{e}-w{w}", op("image_load_mip", 3, more="unorm"), im, tsharp(w, h, f, mode=mode, last_level=n - 1, levels=n), ssharp(), np.column_stack(c + [lv]), case=True, groups=1)
            # one level, a view that begins later, and layers
            c, lv = texels(256, (90, 70), 1)
            run(f"place-one-m{mode}-b{e}", op("image_load", 2, more="unorm"), im, tsharp(90, 70, f, mode=mode), ssharp(), np.column_stack(c), case=True)
            c, lv = texels(256, (90 >> 2, 70 >> 2, 5), 3)
            run(f"place-array-m{mode}-b{e}", op("image_load_mip", 4, "2D_ARRAY", "unorm"), Fill(8 << 20, e), tsharp(90, 70, f, depth=8, kind="2D_ARRAY", mode=mode, base_level=2, last_level=4, levels=7, base_layer=3), ssharp(), np.column_stack(c + [lv]), case=True)
    for mode in (0, 5, 9):
        for e, f in WHOLE.items():
            for size in ((40, 30, 20), (130, 70, 9)):
                n = levels_of(*size); c, lv = texels(512, size, n, True)
                run(f"place-3d-m{mode}-b{e}-w{size[0]}", op("image_load_mip", 4, "3D", "unorm"), Fill(16 << 20, e), tsharp(size[0], size[1], f, depth=size[2], kind="3D", mode=mode, last_level=n - 1, levels=n), ssharp(), np.column_stack(c + [lv]), case=True, groups=1)


SAFE = {56: 4, 1: 1, 7: 2, 13: 2, 71: 8, 22: 4, 36: 4}  # filtered formats the model knew, and their bytes


def soft(f, size, seed):
    """Memory of made-up texels: in the float formats numbers from an eighth to two, of both signs."""
    return Fill(size, seed, *{13: (0x8fff8fff, 0x30003000), 71: (0x8fff8fff, 0x30003000), 22: (0x81ffffff, 0x3e000000), 36: (0x1fc7f8ff, 0x60180300)}.get(f, (0xffffffff, 0)))


def sampled(name, f, kind, call, regs, lanes, mode=0, wide=(37, 21), more=None, n=256, **how):
    """A sample of an image of whole mip levels: `call` its instruction, `lanes` its registers."""
    w, h = wide; d = {"3D": 9, "2D_ARRAY": 4, "CUBE": 6}.get(kind, 1); levels = levels_of(w, h, d if kind == "3D" else 1)
    view = dict(last_level=levels - 1, levels=levels); view.update(more or {})
    im = soft(f, 4 << 20, 5)
    return run(name, op(call, regs, kind, dmask=1 if 'gather' in call else 15), im, tsharp(w, h, f, depth=d, kind=kind, mode=mode, **view), ssharp(**how), lanes, case=True)


def coords(kind, n=256, w=37):
    c = rng.uniform(-0.3, 1.3, (n, 3))
    if kind == "2D_ARRAY":
        c[:, 2] = rng.integers(0, 4, n)
    if kind == "CUBE":
        c[:, :2] = rng.uniform(1.0, 2.0, (n, 2)); c[:, 2] = rng.integers(0, 6, n)
    return c[:, : {"1D": 1, "2D": 2}.get(kind, 3)].astype(np.float32)


def levels():
    """The level by hand: its rounding, the bias, the limits, the filters on each side of level 0, between levels."""
    for kind in ("2D", "2D_ARRAY", "3D", "CUBE"):
        wide = (32, 32) if kind == "CUBE" else (37, 21)
        for f in SAFE if kind != "2D_ARRAY" else (56,):
            for mip in (1, 2):
                c = coords(kind); lod = rng.uniform(-1, 6.5, (256, 1)); lod[::7] = 0
                sampled(f"levels-{kind.lower()}-f{f}-mip{mip}", f, kind, "image_sample_l", c.shape[1] + 1, np.column_stack([c, lod]), wide=wide, mip=mip)
    c = coords("2D"); at = np.column_stack([c, rng.uniform(-3, 8, 256)])
    for filt in (2, 3):
        for call, regs in (("image_sample_l", 3), ("image_sample_lz", 2), ("image_gather4_l", 3)):
            sampled(f"levels-long-{call[6:]}-{filt}", 56, "2D", call, regs, at[:, :regs], mag=filt, both=filt, ratio=4, mip=2)
    near = np.column_stack([c, (rng.integers(-300, 700, 256) + 0.5) / 256])
    for mip in (0, 1, 2):
        for mag in (0, 1):
            for low in (0, 1):
                for k, how in enumerate((dict(), dict(bias=-300), dict(bias=700), dict(lo=300, hi=900), dict(lo=0, hi=200, bias=100))):
                    sampled(f"levels-pick-mip{mip}-{mag}{low}-{k}", 56, "2D", "image_sample_l", 3, near if k % 2 else at, mag=mag, linear=bool(low), mip=mip, **how)
        for k, more in enumerate((dict(base_level=2, last_level=4), dict(min_lod=600), dict(base_level=1, min_lod=600), dict(last_level=3, min_lod=1000))):
            sampled(f"levels-view-mip{mip}-{k}", 56, "2D", "image_sample_l", 3, at, more=more, mip=mip)
            sampled(f"levels-lz-mip{mip}-{k}", 56, "2D", "image_sample_lz", 2, c, more=more, mip=mip, bias=130, lo=70)
            sampled(f"levels-gather-mip{mip}-{k}", 56, "2D", "image_gather4_l", 3, at, more=more, mip=mip)
    for mode in (5, 6, 9, 10):
        sampled(f"levels-tiled-m{mode}", 56, "2D", "image_sample_l", 3, at, mode=mode, mip=2, wide=(300, 200))


def steps():
    """The level by the quad's lanes, by given slopes, with a bias or a least one of the lane's own."""
    for kind in ("1D", "2D", "2D_ARRAY", "3D", "CUBE"):
        wide = {"CUBE": (64, 64), "1D": (300, 1)}.get(kind, (90, 47)); n = 1 if kind == "1D" else 2 if kind != "3D" else 3
        c = np.repeat(coords(kind, 64), 4, 0).astype(np.float64)
        c[:, :n] += rng.uniform(-1, 1, (256, n)) * np.repeat(np.exp2(rng.uniform(-8, 0, (64, 1))), 4, 0)
        slopes = rng.uniform(-1, 1, (256, 2 * n)) * np.exp2(rng.uniform(-8, 0, (256, 1)))
        for k, how in enumerate((dict(mip=2), dict(mip=1, bias=200), dict(mip=2, lo=100, hi=900))):
            r = c.shape[1]
            sampled(f"steps-{kind.lower()}-{k}", 56, kind, "image_sample", r, c, wide=wide, **how)
            sampled(f"steps-b-{kind.lower()}-{k}", 56, kind, "image_sample_b", r + 1, np.column_stack([rng.uniform(-3, 3, 256), c]), wide=wide, **how)
            sampled(f"steps-cl-{kind.lower()}-{k}", 56, kind, "image_sample_cl", r + 1, np.column_stack([c, rng.uniform(-1, 7, 256)]), wide=wide, **how)
            if 2 * n + r <= 8:
                sampled(f"steps-d-{kind.lower()}-{k}", 56, kind, "image_sample_d", 2 * n + r, np.column_stack([slopes, c]), wide=wide, **how)


HALVES = "image_load v[12:13], v[2:3], s[16:23] dmask:0xf dim:SQ_RSRC_IMG_2D unorm d16"
PACKED = {128: 1, 129: 2, 130: 4, 132: 4, 133: 2, 134: 2, 135: 2, 136: 2}


def reads(name, f, im, w=64, h=64, mode=0, **view):
    """One format every way: loads, in halves too, point samples, filters on one level, between two, of a cube."""
    n = levels_of(w, h); full = dict(mode=mode, last_level=n - 1, levels=n); full.update(view)
    c, lv = texels(256, (w, h), n)
    run(f"{name}-load", op("image_load_mip", 3, more="unorm"), im, tsharp(w, h, f, **full), ssharp(), np.column_stack(c + [lv]), case=True)
    run(f"{name}-d16", HALVES, im, tsharp(w, h, f, **full), ssharp(), np.column_stack(texels(256, (w, h), 1)[0]), case=True)
    c = rng.uniform(-0.1, 1.1, (256, 2)); lod = rng.uniform(-0.5, 3.5, 256)
    run(f"{name}-point", op("image_sample_lz", 2), im, tsharp(w, h, f, **full), ssharp(linear=False), c.astype(np.float32), case=True)
    run(f"{name}-linear", op("image_sample_lz", 2), im, tsharp(w, h, f, **full), ssharp(), c.astype(np.float32), case=True)
    run(f"{name}-between", op("image_sample_l", 3), im, tsharp(w, h, f, **full), ssharp(mip=2), np.column_stack([c, lod]).astype(np.float32), case=True)
    run(f"{name}-cube", op("image_sample_l", 4, "CUBE"), im, tsharp(w, w, f, depth=6, kind="CUBE", **full), ssharp(mip=2), np.column_stack([coords("CUBE"), lod]).astype(np.float32), case=True)


def formats():
    """The formats only images have, and those whose filter was open: 10-10-10-2, signed bytes and halves."""
    for f in PACKED:
        reads(f"format-{f}", f, Fill(2 << 20, f))
    for f in (50, 57, 8, 66, 14, 23):
        reads(f"format-{f}", f, Fill(4 << 20, f))


def blocks():
    """Block-compressed formats, a width that is no whole block; every mode of BC6H and BC7 by itself."""
    for f in range(169, 183):
        for mode, w, h in ((0, 64, 64), (9, 150, 70)):
            if mode == 0:
                reads(f"block-{f}", f, Fill(2 << 20, f))
            else:
                n = levels_of(w, h); c, lv = texels(512, (w, h), n)
                run(f"block-{f}-tiled", op("image_load_mip", 3, more="unorm"), Fill(2 << 20, f), tsharp(w, h, f, mode=mode, last_level=n - 1, levels=n), ssharp(), np.column_stack(c + [lv]), case=True, groups=1)
    c = np.column_stack(texels(512, (256, 256), 1, over=0)[0])
    for m in range(9):
        run(f"block-181-mode{m}", op("image_load", 2, more="unorm"), Fill(1 << 17, m, 0xffffffff ^ ((2 << m) - 1 & 255), 1 << m & 255), tsharp(256, 256, 181), ssharp(), c, case=True, groups=2)
    for f in (179, 180):
        for m in (0, 1, *(k for k in range(32) if k & 3 > 1)):
            run(f"block-{f}-mode{m}", op("image_load", 2, more="unorm"), Fill(1 << 17, m, 0xffffffe0 if m > 1 else 0xfffffffc, m), tsharp(256, 256, f), ssharp(), c, case=True, groups=1)


def corners():
    """Cube filters where three faces meet, on one level and between two, and 3-D ones between two: in which order
    the chip adds its passes up shows in the last places of floats."""
    n = 1024
    for f in (22, 13, 56):
        c = 1.0 + rng.integers(0, 2, (n, 2)) + rng.uniform(-1 / 80, 1 / 80, (n, 2)); at = np.column_stack([np.clip(c, 1, 2), rng.integers(0, 6, n), rng.uniform(0.02, 2.0, n)])
        sampled(f"corners-f{f}", f, "CUBE", "image_sample_l", 4, at, wide=(32, 32), mip=2)
        sampled(f"corners-one-f{f}", f, "CUBE", "image_sample_l", 4, at, wide=(32, 32), mip=1)
        sampled(f"corners-3d-f{f}", f, "3D", "image_sample_l", 4, np.column_stack([rng.uniform(-0.1, 1.1, (4 * n, 3)), rng.uniform(0, 4, 4 * n)]), wide=(37, 21), mip=2)


BATCHES = {"place": place, "levels": levels, "steps": steps, "formats": formats, "blocks": blocks, "corners": corners}

if __name__ == "__main__":
    V.start()
    for b in sys.argv[1:] or list(BATCHES):
        BATCHES[b]()
        print(b, "done")
