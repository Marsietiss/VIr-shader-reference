r"""TRANSLATOR-2, the reference model's IMAGE part (feat/reference-images): chip cases on gfx1036 (RDNA2, the console's
family) for each image rule before the model is changed. Cases go to cases-img\ (not MODEL-FIX-1's cases\); the model
replays them with reference/igpu_tests.rs (LARP_IGPU_CASES=...\cases-img). Run: python -E -P teximg.py [batch ...]

Batches:
  place   one-axis linear places at widths 7, 1000, 4096, 16384: exact 1/512 ties above and below zero (wrap), the
          places of texwidth.py, coordinates from -2 to 3
  blend   two-axis linear samples of random texels: R32F, RGBA32F, R16F, RGBA16F, RGBA8 unorm, R8 unorm, at random
          places and at places of whole 256ths; also infinities and NaN among the texels
  point   point samples at texel edges: exact 1/512 ties, one float step either side, both signs, odd widths
"""
import os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import texprobe as T

T.CASES = os.path.join(T.HERE, "cases-img")
os.makedirs(T.CASES, exist_ok=True)
rng = np.random.default_rng(0x1e6a)


def f32(x):
    return float(np.float32(x))


def r32f_row(w, h=1):
    return np.tile(np.arange(w, dtype=np.float32), h).tobytes()


def place_batch():
    for w in (7, 1000, 4096, 16384):
        tex = r32f_row(w)
        us = []
        # exact ties: place (u*w - 0.5)*256 = n + 1/2, with u exact in f32 where it can be
        for n in list(range(-300, 300, 7)) + [256 * (w // 2) + k for k in range(-40, 40)]:
            us.append(f32(((n + 0.5) / 256.0 + 0.5) / w))
        # one float step either side of those ties
        us += [float(np.nextafter(np.float32(u), np.float32(9))) for u in us[:200]] + [float(np.nextafter(np.float32(u), np.float32(-9))) for u in us[:200]]
        us += [f32(x) for x in rng.uniform(-2.0, 3.0, 1024)]
        n = (len(us) + 255) // 256 * 256
        us += [f32(x) for x in rng.uniform(0.0, 1.0, n - len(us))]
        T.run(f"place-w{w}", T.SAMPLE, tex, w, 1, 22, [(u, 0.5) for u in us], clamp=0)


def texels(fmt, w, h, special=False):
    n = w * h
    if fmt in (22, 77):  # 32-bit floats, 1 or 4 channels
        c = 1 if fmt == 22 else 4
        v = (rng.standard_normal(n * c) * np.exp2(rng.integers(-8, 9, n * c))).astype(np.float32)
        if special:
            pick = rng.integers(0, n * c, n * c // 16)
            v[pick] = rng.choice(np.array([np.inf, -np.inf, np.nan, 0.0, -0.0, 1e-40, 3e38], dtype=np.float32), len(pick))
        return v.tobytes(), 4 * c
    if fmt in (13, 71):  # halves
        c = 1 if fmt == 13 else 4
        v = (rng.standard_normal(n * c) * 4).astype(np.float16)
        if special:
            pick = rng.integers(0, n * c, n * c // 16)
            v[pick] = rng.choice(np.array([np.inf, -np.inf, np.nan, 0.0, 6e-8, 65504], dtype=np.float16), len(pick))
        return v.tobytes(), 2 * c
    if fmt in (56, 1):  # unorm8
        c = 4 if fmt == 56 else 1
        return rng.integers(0, 256, n * c, dtype=np.uint8).tobytes(), c
    raise ValueError(fmt)


def padded_rows(data, row_bytes, h):
    pitch = (row_bytes + 255) // 256 * 256
    return b"".join(data[y * row_bytes:(y + 1) * row_bytes] + b"\0" * (pitch - row_bytes) for y in range(h))


def blend_batch():
    for fmt, name in ((22, "r32f"), (77, "rgba32f"), (13, "r16f"), (71, "rgba16f"), (56, "rgba8"), (1, "r8")):
        for special in (False, True):
            if special and fmt in (56, 1):
                continue
            w, h = 64, 64
            data, tb = texels(fmt, w, h, special)
            tex = padded_rows(data, w * tb, h)
            at = [(f32(x), f32(y)) for x, y in rng.uniform(-0.2, 1.2, (512, 2))]
            # places of whole 256ths on both axes (the weights alone, no rounding of the place)
            at += [(f32(((a + rng.integers(0, 256) / 256.0) + 0.5) / w), f32(((b + rng.integers(0, 256) / 256.0) + 0.5) / h))
                   for a, b in rng.integers(0, w - 1, (512, 2))]
            T.run(f"blend-{name}{'-special' if special else ''}", T.SAMPLE, tex, w, h, fmt, at, clamp=0)


def point_batch():
    for w in (64, 7, 1000):
        tex = r32f_row(w, 4) if w * 4 <= 256 else padded_rows(r32f_row(w), w * 4, 1)
        h = 4 if w * 4 <= 256 else 1
        us = []
        for k in list(range(-3, 4)) + list(range(1, w, max(1, w // 50))):
            for d in (0.0, 1 / 512, -1 / 512, 1 / 1024, -1 / 1024, 3 / 1024, -3 / 1024):
                u = np.float32((k + d) / w)
                us += [float(u), float(np.nextafter(u, np.float32(9))), float(np.nextafter(u, np.float32(-9)))]
        T.run(f"point-w{w}", T.SAMPLE, tex, w, h, 22, [(u, 0.5 / h) for u in us], clamp=0, linear=False)


LOAD = "image_load v[4:7], v[2:3], s[16:23] dmask:0xf dim:SQ_RSRC_IMG_2D unorm"


def channels_batch():
    """What a component the format has not gives, by sample and by load, under the plain select and swapped ones."""
    fmts = {22: 4, 20: 4, 13: 2, 1: 1, 29: 4, 64: 8, 14: 2, 74: 12, 36: 4, 56: 4}
    sels = {"xyzw": (4, 5, 6, 7), "wzyx": (7, 6, 5, 4), "yx10": (5, 4, 1, 0), "zw01": (6, 7, 0, 1)}
    w = h = 8
    for fmt, size in fmts.items():
        data = rng.integers(0, 256, w * h * size, dtype=np.uint8)
        if fmt in (22, 64, 74):  # finite floats only
            data = (rng.standard_normal(w * h * size // 4) * 3).astype(np.float32).view(np.uint8)
        tex = padded_rows(data.tobytes(), w * size, h)
        for sn, sel in sels.items():
            old = T.tsharp
            T.tsharp = lambda base, ww, hh, f, sel_=sel: old(base, ww, hh, f, sel_)
            try:
                cen = [((x + 0.5) / w, (y + 0.5) / h) for y in range(h) for x in range(w)]
                T.run(f"chan-f{fmt}-{sn}-sample", T.SAMPLE, tex, w, h, fmt, cen, clamp=2, linear=False)
                ints = [(struct.unpack("<f", struct.pack("<I", x))[0], struct.unpack("<f", struct.pack("<I", y))[0]) for y in range(h) for x in range(w)]
                T.run(f"chan-f{fmt}-{sn}-load", LOAD, tex, w, h, fmt, ints)
            finally:
                T.tsharp = old


BATCHES = {"place": place_batch, "blend": blend_batch, "point": point_batch, "chan": channels_batch}

if __name__ == "__main__":
    print("device", T.gpu.name)
    for b in sys.argv[1:] or list(BATCHES):
        BATCHES[b]()
        print(b, "done")
    print(len(os.listdir(T.CASES)), "case files in", T.CASES)
