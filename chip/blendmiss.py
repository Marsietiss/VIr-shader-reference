r"""TRANSLATOR-2: the lanes where gfx1036's float bilinear result is not the exact sum rounded once (blendfit.py's best
fit): the chip's value against the exact one in ulps of the result, and the exact value's place inside its ulp."""
import glob, os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from fractions import Fraction as Q
import blendfit as B

def exact(t, a, b):
    a, b = Q(a), Q(b)
    return (1 - a) * (1 - b) * Q(float(t[0])) + a * (1 - b) * Q(float(t[1])) + (1 - a) * b * Q(float(t[2])) + a * b * Q(float(t[3]))

for name in sys.argv[1:]:
    rows = []
    for p in sorted(glob.glob(os.path.join(B.HERE, "cases-img", f"tex-blend-{name}-*.case"))):
        mem, out = B.parse(p)
        img, coords, chip = mem[1][1], mem[2][1], out[0][1]
        first = (out[0][0] - mem[3][0]) // 16
        for lane in range(len(chip) // 16):
            u, v = struct.unpack_from("<ff", coords, 8 * (first + lane))
            got = struct.unpack_from("<4f", chip, 16 * lane)
            (x0, a), (y0, b) = B.place(u, B.W), B.place(v, B.H)
            t = [B.texel(img, name, x0 + dx, y0 + dy) for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1))]
            for c in range(4 if B.FMT[name][2] == 4 else 1):
                tc = [x[c] for x in t]
                if not all(np.isfinite(tc)):
                    continue
                e = exact(tc, a, b)
                r = np.float32(float(e))
                if r == np.float32(got[c]):
                    continue
                ulp = Q(float(np.spacing(np.float32(abs(r)))))
                lo = np.float32(float(e))
                pos = (e - Q(float(lo))) / ulp if ulp else Q(0)
                ts = [abs(x) for x in ((1-Q(a))*(1-Q(b))*Q(float(tc[0])), Q(a)*(1-Q(b))*Q(float(tc[1])), (1-Q(a))*Q(b)*Q(float(tc[2])), Q(a)*Q(b)*Q(float(tc[3])))]
                rows.append((float((Q(float(got[c])) - e) / ulp), float(pos), a * 256, b * 256, [float(x) for x in tc], float(e), got[c], float(max(ts) / abs(e)) if e else 0.0, first + lane))
    print(f"{name}: {len(rows)} misses")
    signs = sum(1 for r in rows if r[0] > 0)
    print(f"  chip above exact in {signs}, below in {len(rows) - signs}; |chip - exact| in ulps: max {max((abs(r[0]) for r in rows), default=0):.3f}")
    ratios = sorted(r[7] for r in rows)
    print("  largest term / result at the misses: min %.3g median %.3g max %.3g" % (ratios[0], ratios[len(ratios)//2], ratios[-1]) if rows else "")
    print("  misses in the random half (lanes < 512):", sum(1 for r in rows if r[8] < 512), "in the whole-256ths half:", sum(1 for r in rows if r[8] >= 512))
    for r in rows[:0]:
        print(f"  {r[0]:+.3f} ulp, exact at {r[1]:+.3f} of its ulp, a {r[2]:.0f}/256 b {r[3]:.0f}/256, texels {['%.6g' % x for x in r[4]]}")
