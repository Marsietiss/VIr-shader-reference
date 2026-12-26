r"""TRANSLATOR-2: half-float blends (cases-img tex-blend-*16f*): each texel aligned to the largest texel's leading bit
and kept W bits below it (cut toward zero, floor, ties even; the largest over all four texels or the weighted ones),
then the f32 rule (sum floored to 35 bits, 29 even, 24 even). Run: python -E -P blendfit8.py [glob]"""
import os, sys, math, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = sys.argv[:1] + [sys.argv[1] if len(sys.argv) > 1 else "tex-blend-*16f*.case"]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "blendfit7.py")).read().split("\nhit = {")[0])


def ex(x):
    n, d = abs(x).numerator, abs(x).denominator
    e = n.bit_length() - d.bit_length()
    return e - 1 if Q(n, d) < Q(2) ** e else e


def cut(y, mode):
    if mode == "trunc": return Q(math.trunc(y))
    f = math.floor(y)
    if mode == "floor": return Q(f)
    r = y - f
    return Q(f + (1 if (r > Q(1, 2) or (r == Q(1, 2) and f % 2)) else 0))


hits = {}
for (t, a, b, got) in rows:
    w = [(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b]
    for ref, W, mode in itertools.product(("all4", "nzw"), range(11, 26), ("trunc", "floor", "even")):
        es = [ex(x) for x, ww in zip(t, w) if x and (ref == "all4" or ww)]
        if es:
            q = Q(2) ** (max(es) - W + 1)
            tt = [cut(x / q, mode) * q for x in t]
        else:
            tt = t
        S = sum(x * ww for x, ww in zip(tt, w))
        v = np.float32(float(rnd(rp(floor_bits(S, 35), 29, "even"))))
        k = f"{ref}: texels kept {W} bits below the largest's leading bit, {mode}"
        hits[k] = hits.get(k, 0) + int(v.view(np.uint32) == got or (v == 0 and np.uint32(got).view(np.float32) == 0))
print(len(rows), "finite half components")
for k, n in sorted(hits.items(), key=lambda kv: -kv[1])[:10]:
    print(f"  {n:6}  {k}")
