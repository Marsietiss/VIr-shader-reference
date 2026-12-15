"""Fit the texel a point sample takes at an edge (gfx1036): rerun teximg's point coords, try rules."""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import texprobe as T
import teximg as I

def rules(u, w):
    x = float(np.float32(u)) * w           # exact in f64 for these widths
    f = x * 256.0
    yield "floor", math.floor(x)
    yield "snap256-even", math.floor(round(f) / 256.0)            # python round = ties even
    yield "snap256-up", math.floor(math.floor(f + 0.5) / 256.0)
    yield "snap256-down", math.floor(math.ceil(f - 0.5) / 256.0)
    yield "snap512-even", math.floor(round(x * 512.0) / 512.0)
    yield "f32mul-floor", math.floor(float(np.float32(np.float32(u) * np.float32(w))))
    yield "snap-1/512-up", math.floor(x + 1 / 512)

total, ok, miss = 0, {}, {}
for w in (64, 7, 1000):
    tex = I.r32f_row(w, 4) if w * 4 <= 256 else I.padded_rows(I.r32f_row(w), w * 4, 1)
    h = 4 if w * 4 <= 256 else 1
    us = []
    for k in list(range(-3, 4)) + list(range(1, w, max(1, w // 50))):
        for d in (0.0, 1 / 512, -1 / 512, 1 / 1024, -1 / 1024, 3 / 1024, -3 / 1024):
            u = np.float32((k + d) / w)
            us += [float(u), float(np.nextafter(u, np.float32(9))), float(np.nextafter(u, np.float32(-9)))]
    out = T.run(f"pf-w{w}", T.SAMPLE, tex, w, h, 22, [(u, 0.5 / h) for u in us], clamp=0, linear=False, case=False)
    for u, o in zip(us, out):
        got = int(np.frombuffer(np.uint32(o[0]).tobytes(), np.float32)[0])
        total += 1
        for name, i in rules(u, w):
            if i % w == got:
                ok[name] = ok.get(name, 0) + 1
            else:
                miss.setdefault(name, []).append((w, u, u * w, got))
print("lanes", total)
for name in ok | miss:
    print(f"{name:16} {ok.get(name,0):5}  misses {len(miss.get(name,[]))}  first {miss.get(name,[])[:3]}")
