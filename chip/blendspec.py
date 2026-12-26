r"""TRANSLATOR-2: blend lanes with an infinity or NaN among the weighted texels (cases-img tex-blend-*-special*): what
the chip gives, by the kinds of the weighted texels (and the finite lanes' rule check). Run: python -E -P blendspec.py"""
import glob, os, struct, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import blendfit as B
c = Counter(); ex = {}
for p in sorted(glob.glob(os.path.join(B.HERE, "cases-img", "tex-blend-*-special*.case"))):
    name = os.path.basename(p)[len("tex-blend-"):].split("-")[0]
    mem, out = B.parse(p)
    img, coords, chip = mem[1][1], mem[2][1], out[0][1]
    first = (out[0][0] - mem[3][0]) // 16
    for lane in range(len(chip) // 16):
        u, v = struct.unpack_from("<ff", coords, 8 * (first + lane))
        got = struct.unpack_from("<4I", chip, 16 * lane)
        (x0, a), (y0, b) = B.place(u, B.W), B.place(v, B.H)
        w = [(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b]
        t = [B.texel(img, name, x0 + dx, y0 + dy) for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1))]
        for ch in range(4 if B.FMT[name][2] == 4 else 1):
            tc = [float(x[ch]) for x in t]
            kinds = "".join(("N" if np.isnan(x) else "+I" if x == np.inf else "-I" if x == -np.inf else "f") if ww else "_" for x, ww in zip(tc, w))
            if all(k in "f_" for k in kinds): continue
            key = ("h" if "16" in name else "s") + " " + "".join(sorted(k for k in kinds.replace("_", "").replace("f", "") if k != "I"))  # kinds present
            g = got[ch]; cls = "nan" if (g >> 23 & 255) == 255 and g & 0x7fffff else "+inf" if g == 0x7f800000 else "-inf" if g == 0xff800000 else "finite"
            sig = ("h" if "16" in name else "s") + " weighted " + ",".join(sorted(set(k for k in [("N" if np.isnan(x) else "+I" if x > 0 else "-I") for x, ww in zip(tc, w) if ww and not np.isfinite(x)])))
            c[(sig, cls, hex(g) if cls == "nan" else "")] += 1
            ex.setdefault((sig, cls), (name, [hex(np.float32(x).view(np.uint32)) for x in tc], float(a * 256), float(b * 256), hex(g)))
for k, n in sorted(c.items()): print(f"{n:5}  {k}")
for k, v in sorted(ex.items()): print(k, v)
