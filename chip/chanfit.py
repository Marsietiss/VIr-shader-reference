r"""TRANSLATOR-2: what gfx1036 gives for each result component of a sample and a load (cases-img\tex-chan-*), against the
texel's own components: X, Y, Z, W of the format, 0 or 1. One line per format, select and instruction."""
import glob, os, struct, sys, re
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import blendfit as B

def small_float(bits, man, exp=5):
    e, m = bits >> man, bits & ((1 << man) - 1)
    if e == 0: return np.float32(m / (1 << man) * 2.0 ** (1 - 15))
    if e == 31: return np.float32(np.inf if m == 0 else np.nan)
    return np.float32((1 + m / (1 << man)) * 2.0 ** (e - 15))

def comps(fmt, b):
    if fmt == 22: return [struct.unpack("<f", b[:4])[0]]
    if fmt == 20: return [struct.unpack("<I", b[:4])[0]]
    if fmt == 13: return [float(np.frombuffer(b[:2], np.float16)[0])]
    if fmt == 1: return [np.float32(b[0] / 255.0)]
    if fmt == 29: return [float(x) for x in np.frombuffer(b[:4], np.float16)]
    if fmt == 64: return list(struct.unpack("<2f", b[:8]))
    if fmt == 14: return [np.float32(b[0] / 255.0), np.float32(b[1] / 255.0)]
    if fmt == 74: return list(struct.unpack("<3f", b[:12]))
    if fmt == 36:
        v = struct.unpack("<I", b[:4])[0]
        return [small_float(v & 0x7ff, 6), small_float(v >> 11 & 0x7ff, 6), small_float(v >> 22, 5)]
    if fmt == 56: return [np.float32(x / 255.0) for x in b[:4]]

SIZE = {22: 4, 20: 4, 13: 2, 1: 1, 29: 4, 64: 8, 14: 2, 74: 12, 36: 4, 56: 4}
for p in sorted(glob.glob(os.path.join(B.HERE, "cases-img", "tex-chan-*.case"))):
    fmt, sel, how = re.match(r".*tex-chan-f(\d+)-(\w+)-(\w+)-\d+\.case", p).groups()
    fmt = int(fmt)
    mem, out = B.parse(p)
    img, chip = mem[1][1], out[0][1]
    pitch = (8 * SIZE[fmt] + 255) // 256 * 256
    seen = [Counter() for _ in range(4)]
    for lane in range(64):
        x, y = lane % 8, lane // 8
        c = comps(fmt, img[y * pitch + x * SIZE[fmt]: y * pitch + (x + 1) * SIZE[fmt]])
        got = struct.unpack_from("<4I", chip, 16 * lane)
        for k in range(4):
            g = got[k]; gf = struct.unpack("<f", struct.pack("<I", g))[0]
            names = []
            for i, v in enumerate(c):
                if (fmt == 20 and g == v) or (fmt != 20 and np.float32(v) == np.float32(gf)):
                    names.append("XYZW"[i])
            if g == 0: names.append("0")
            if g == 0x3f800000 or (fmt == 20 and g == 1): names.append("1")
            seen[k]["/".join(names) or f"other {g:08x}"] += 1
    print(f"f{fmt:<3} {sel} {how:6}", "  ".join(s.most_common(1)[0][0] + ("" if s.most_common(1)[0][1] == 64 else f"({s.most_common(1)[0][1]})") for s in seen))
