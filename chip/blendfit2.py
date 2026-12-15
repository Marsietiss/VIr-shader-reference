r"""TRANSLATOR-2: gfx1036's float bilinear sum, finite precision: candidate rules fitted on every finite float component of
cases-img\tex-blend-{r32f,rgba32f,r16f,rgba16f}*. Rules: (t) each of the four terms w*texel rounded to p bits, summed
exactly, rounded to f32 (nearest even); (a) the terms aligned to the largest one's exponent and cut (toward -inf or
toward zero) k bits below its last place, summed, rounded to f32."""
import glob, os, struct, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from fractions import Fraction as Q
import blendfit as B

def rnd(x, p, mode="even"):
    if x == 0: return Q(0)
    e = math.floor(math.log2(abs(x))) if True else 0
    # exact exponent of a Fraction
    n, d = abs(x).numerator, abs(x).denominator
    e = n.bit_length() - d.bit_length()
    if Q(n, d) < Q(2) ** e: e -= 1
    q = Q(2) ** (e - p + 1)
    m = x / q
    if mode == "even":
        f = math.floor(m); r = m - f
        f = f + (1 if r > Q(1, 2) or (r == Q(1, 2) and f % 2) else 0)
    elif mode == "floor":
        f = math.floor(m)
    else:
        f = math.trunc(m)
    return f * q

def f32q(x):
    return Q(float(np.float32(float(rnd(x, 24))))) if x != 0 else Q(0)

def terms(t, a, b):
    a, b = Q(a), Q(b)
    return [(1 - a) * (1 - b) * Q(float(t[0])), a * (1 - b) * Q(float(t[1])), (1 - a) * b * Q(float(t[2])), a * b * Q(float(t[3]))]

def exp2(x):
    n, d = abs(x).numerator, abs(x).denominator
    e = n.bit_length() - d.bit_length()
    if Q(n, d) < Q(2) ** e: e -= 1
    return e

def rules():
    out = {}
    for p in (24, 25, 26, 27, 28, 30, 32, 36, 40):
        out[f"terms to {p} bits (even), exact sum"] = (lambda p: lambda ts: sum(rnd(x, p) for x in ts))(p)
    for k in (1, 2, 3, 4, 5, 6, 8, 10, 12):
        for mode in ("floor", "trunc"):
            def r(ts, k=k, mode=mode):
                big = max((exp2(x) for x in ts if x != 0), default=0)
                q = Q(2) ** (big - 23 - k)
                cut = (lambda m: math.floor(m)) if mode == "floor" else (lambda m: math.trunc(m))
                return sum(cut(x / q) * q for x in ts)
            out[f"aligned to the largest, {k} bits below its last place, {mode}"] = r
    for p in (24, 25, 26, 27, 28, 30, 32, 36):
        def lx(ts, p=p):
            r0 = rnd(ts[0] + ts[1], p) if ts[0] + ts[1] else Q(0)
            r1 = rnd(ts[2] + ts[3], p) if ts[2] + ts[3] else Q(0)
            return r0 + r1
        def ly(ts, p=p):
            c0 = rnd(ts[0] + ts[2], p) if ts[0] + ts[2] else Q(0)
            c1 = rnd(ts[1] + ts[3], p) if ts[1] + ts[3] else Q(0)
            return c0 + c1
        out[f"rows (x) summed to {p} bits, then the two"] = lx
        out[f"columns (y) summed to {p} bits, then the two"] = ly
    orders = {"00 10 01 11": (0, 1, 2, 3), "00 01 10 11": (0, 2, 1, 3), "11 01 10 00": (3, 2, 1, 0), "11 10 01 00": (3, 1, 2, 0)}
    for p in (24, 26, 28, 30, 32, 34):
        for on, o in orders.items():
            def seq(ts, p=p, o=o):
                acc = Q(0)
                for i in o:
                    acc = acc + ts[i]
                    acc = rnd(acc, p) if acc else Q(0)
                return acc
            out[f"accumulated {on}, rounded to {p} bits at each add"] = seq
    return out

def final_rules():
    # the exact sum cut to k bits below the result's last place (toward zero or -inf), then to f32 with ties even,
    # away from zero or up
    out = {}
    for k in (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 60):
        for cut in ("trunc", "floor"):
            for tie in ("even", "away", "up"):
                def r(sm, k=k, cut=cut, tie=tie):
                    if sm == 0: return Q(0)
                    e = exp2(sm)
                    q = Q(2) ** (e - 23 - k)
                    m = sm / q
                    m = math.trunc(m) if cut == "trunc" else math.floor(m)
                    x = m * q
                    q24 = Q(2) ** (exp2(x) - 23) if x else Q(1)
                    y = x / q24; f = math.floor(y); fr = y - f
                    if fr > Q(1, 2): f += 1
                    elif fr == Q(1, 2):
                        f += {"even": f % 2, "away": 1 if x > 0 else 0, "up": 1}[tie]
                    return f * q24
                out[f"sum cut {k} bits below the result's last place ({cut}), ties {tie}"] = r
    return out

FR = final_rules()
R = rules()
hits = {k: 0 for k in R}; total = 0
for p in sorted(glob.glob(os.path.join(B.HERE, "cases-img", sys.argv[1] if len(sys.argv) > 1 else "tex-blend-*f*.case"))):
    name = os.path.basename(p)[len("tex-blend-"):].split("-")[0]
    mem, out = B.parse(p)
    img, coords, chip = mem[1][1], mem[2][1], out[0][1]
    first = (out[0][0] - mem[3][0]) // 16
    for lane in range(len(chip) // 16):
        u, v = struct.unpack_from("<ff", coords, 8 * (first + lane))
        got = struct.unpack_from("<4I", chip, 16 * lane)
        (x0, a), (y0, b) = B.place(u, B.W), B.place(v, B.H)
        t = [B.texel(img, name, x0 + dx, y0 + dy) for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1))]
        for c in range(4 if B.FMT[name][2] == 4 else 1):
            tc = [x[c] for x in t]
            if not all(np.isfinite(tc)): continue
            total += 1
            ts = terms(tc, a, b)
            sm = sum(ts)
            for k, f in FR.items():
                v = f(sm)
                v32 = np.float32(float(v))
                hits.setdefault(k, 0)
                hits[k] += int(v32.view(np.uint32) == got[c] or (v32 == 0 and np.uint32(got[c]).view(np.float32) == 0))
            for k, f in R.items():
                s = f(ts)
                v32 = np.float32(float(rnd(s, 24))) if s != 0 else np.float32(0.0)
                hits[k] += int(v32.view(np.uint32) == got[c] or (v32 == 0 and np.uint32(got[c]).view(np.float32) == 0))
print(total, "finite float components")
for k, n in sorted(hits.items(), key=lambda kv: -kv[1])[:10]:
    print(f"  {n:6}  {k}")
