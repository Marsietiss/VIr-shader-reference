"""TRANSLATOR-2 item 3: the place a LINEAR sample takes on gfx1036 (RDNA2, the console's family), at the
places of filter_probe_tests.rs (the 5080's probe): R32_FLOAT images of one row, texel i holds i, widths
2, 7, 128, 1000, 4096, 16384; the result IS the place. Writes texwidth.bin (u bits, result bits per sample,
the probe's order) and prints the same rules. Run: python -I texwidth.py"""
import os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import texprobe as T

WIDTHS = (2, 7, 128, 1000, 4096, 16384)
PER = 8192


def places():
    seed = 0x5eedf11e
    out = []
    for w in WIDTHS + (2, 2):  # (the probe's two-wide R16_FLOAT and R8_UNORM come last)
        base = (w // 2 - 1) + 0.5
        out += [np.float32((base + j / 4096.0) / w) for j in range(PER // 2)]
        for _ in range(PER // 2):
            seed = (seed * 6364136223846793005 + 1442695040888963407) % (1 << 64)
            r = seed >> 33
            x = 0.5 + (r / float(1 << 31)) * (w - 1.0)
            out.append(np.float32(x / w))
    return out


def rules():
    ex = lambda u, w: (float(u) * w - 0.5) * 256.0
    v = [("nearest, ties away (the reference)", lambda u, w: np.sign(ex(u, w)) * np.floor(abs(ex(u, w)) + 0.5)),
         ("nearest, ties to even", lambda u, w: float(np.round(ex(u, w)))),
         ("down (floor)", lambda u, w: np.floor(ex(u, w))),
         ("nearest of u * width in f32", lambda u, w: np.floor((float(np.float32(u) * np.float32(w)) - 0.5) * 256.0 + 0.5))]
    for k in (16, 18, 19, 20, 21, 22, 23, 24, 26):
        v.append((f"u cut to {k} bits, then nearest, ties up",
                  (lambda k: lambda u, w: np.floor((np.floor(float(u) * 2.0 ** k) / 2.0 ** k * w - 0.5) * 256.0 + 0.5))(k)))
    return v


def main():
    print("device", T.gpu.name)
    us = places()
    rows = []
    for n, w in enumerate(WIDTHS):
        part = us[n * PER:(n + 1) * PER]
        tex = np.arange(w, dtype=np.float32).tobytes()
        r = T.run(f"width{w}", T.SAMPLE, tex, w, 1, 22, [(float(u), 0.5) for u in part], case=False)
        got = r[:PER, 0].view(np.float32)
        rows += list(zip(part, got))
        p = got.astype(np.float64) * 256.0
        print(f"R32_FLOAT width {w}: on the 256ths {np.mean(p == np.round(p)) * 100:.2f} %")
        for name, f in rules():
            hit = sum(1 for u, x in zip(part, p) if f(u, w) == x)
            print(f"  {hit:5} of {PER}  {name}")
    with open(os.path.join(T.HERE, "texwidth.bin"), "wb") as fh:
        for u, g in rows:
            fh.write(struct.pack("<If", np.float32(u).view(np.uint32), g))


if __name__ == "__main__":
    main()
