r"""Fit seamless cube filtering on gfx1036 against a model: neighbour texels by projection, the corner texel from the other three."""
import os, sys, math
from fractions import Fraction as Fr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import cubeprobe as C

# face: ma vector, s vector, t vector (D3D cube layout)
F = [((1,0,0),(0,0,-1),(0,-1,0)), ((-1,0,0),(0,0,1),(0,-1,0)), ((0,1,0),(1,0,0),(0,0,1)),
     ((0,-1,0),(1,0,0),(0,0,-1)), ((0,0,1),(1,0,0),(0,-1,0)), ((0,0,-1),(-1,0,0),(0,-1,0))]
dot = lambda a, b: sum(x * y for x, y in zip(a, b))

def texel_at(f, i, j, W):
    """The texel (face, x, y) for (i, j) of face f, one past an edge allowed; None for a corner."""
    if 0 <= i < W and 0 <= j < W:
        return f, i, j
    if not (0 <= i < W) and not (0 <= j < W):
        return None
    cs, ct = 2 * i + 1 - W, 2 * j + 1 - W
    ma, s, t = F[f]
    d = [W * ma[k] + cs * s[k] + ct * t[k] for k in range(3)]
    ax = max(range(3), key=lambda k: abs(d[k]))
    for g, (ma2, s2, t2) in enumerate(F):
        if ma2[ax] != 0 and ma2[ax] * d[ax] > 0:
            m = abs(d[ax]); sp, tp = dot(d, s2), dot(d, t2)
            return g, math.floor(Fr(sp + m, 2 * m) * W), math.floor(Fr(tp + m, 2 * m) * W)

def val(t):
    g, x, y = t
    return g * 10000 + y * 100 + x

def model(u, v, face, W, corner):
    f = 0 if math.isnan(face) else min(max(int(math.floor(face)), 0), 5)
    def place(c):
        fx = round(((c - 1.0) * W - 0.5) * 256)      # python round: ties even
        return fx // 256, (fx % 256) / 256
    (i, a), (j, b) = place(u), place(v)
    cells = {(di, dj): texel_at(f, i + di, j + dj, W) for di in (0, 1) for dj in (0, 1)}
    vals = {k: (val(t) if t else None) for k, t in cells.items()}
    miss = [k for k, x in vals.items() if x is None]
    for k in miss:
        others = [x for x in vals.values() if x is not None]
        vals[k] = corner(others)
    wts = {(0, 0): (1 - a) * (1 - b), (1, 0): a * (1 - b), (0, 1): (1 - a) * b, (1, 1): a * b}
    return sum(wts[k] * vals[k] for k in vals)

rng = np.random.default_rng(11); w = 8
lanes = []
for f in range(6):
    lanes += [(float(np.float32(rng.uniform(1, 2))), float(np.float32(rng.uniform(1, 2))), float(f)) for _ in range(64)]
    e = lambda: float(np.float32(rng.choice([rng.uniform(1, 1 + 1 / w), rng.uniform(2 - 1 / w, 2)])))
    lanes += [(e(), float(np.float32(rng.uniform(1, 2))), float(f)) for _ in range(64)]
    lanes += [(float(np.float32(rng.uniform(1, 2))), e(), float(f)) for _ in range(64)]
    lanes += [(e(), e(), float(f)) for _ in range(64)]
out = C.run("fit", C.faces_r32f(w), w, 22, lanes, True, case=False)
chip = [float(np.frombuffer(np.uint32(r[0]).tobytes(), np.float32)[0]) for r in out]
corners = {"exact third": lambda o: sum(o) / 3, "x 21845/65536": lambda o: sum(o) * 21845 / 65536,
           "x f32(1/3)": lambda o: sum(o) * float(np.float32(1 / 3))}
for name, cfn in corners.items():
    bad = []; corner_lanes = 0
    for l, c in zip(lanes, chip):
        m = model(*l, w, cfn)
        if abs(float(np.float32(m)) - c) > max(abs(c), 1) * 3e-7:
            bad.append((l, c, m))
    print(f"{name:16} fit {len(lanes) - len(bad)} of {len(lanes)}; first misses {[(tuple(round(x, 5) for x in l), c, round(m, 4)) for l, c, m in bad[:3]]}")
