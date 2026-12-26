r"""TRANSLATOR-2: R11G11B10F blends (cases-img tex-blend-r11g11b10f*): texels decoded to exact values, then the f32 rule
(floor 35, 29, 24) with each texel first cut k bits below the leading bit of the largest weighted texel (the halves'
rule has 21), or not. Run: python -E -P blendfit36.py"""
import glob, os, struct, sys, itertools, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = sys.argv[:1] + ["tex-blend-r16f-00.case"]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "blendfit8.py")).read().split("\nhits = {}")[0])


def small(bits, width):
    mb = width - 5; e = bits >> mb & 31; m = bits & ((1 << mb) - 1)
    return Q(m, 1 << mb) * Q(2) ** -14 if e == 0 else (1 + Q(m, 1 << mb)) * Q(2) ** (e - 15)


rows36 = []
for p in sorted(glob.glob(os.path.join(B.HERE, "cases-img", "tex-blend-r11g11b10f-*.case"))):
    mem, out = B.parse(p)
    img, coords, chip = mem[1][1], mem[2][1], out[0][1]
    first = (out[0][0] - mem[3][0]) // 16
    for lane in range(len(chip) // 16):
        u, v = struct.unpack_from("<ff", coords, 8 * (first + lane))
        got = struct.unpack_from("<4I", chip, 16 * lane)
        (x0, a), (y0, b) = B.place(u, 64), B.place(v, 64)
        t = [struct.unpack_from("<I", img, ((y0 + dy) % 64) * 256 + ((x0 + dx) % 64) * 4)[0] for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1))]
        for ch, (lo, wd) in enumerate(((0, 11), (11, 11), (22, 10))):
            rows36.append(([small(x >> lo & ((1 << wd) - 1), wd) for x in t], Q(a), Q(b), got[ch]))
hits = {}
for (t, a, b, got) in rows36:
    w = [(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b]
    for W, mode in [(None, None)] + list(itertools.product(range(8, 25), ("trunc", "floor", "even"))):
        es = [ex(x) for x, ww in zip(t, w) if x and ww]
        if W and es:
            q = Q(2) ** (max(es) - W + 1); tt = [cut(x / q, mode) * q for x in t]
        else:
            tt = t
        v = np.float32(float(rnd(rp(floor_bits(sum(x * ww for x, ww in zip(tt, w)), 35), 29, "even"))))
        k = "exact texels" if W is None else f"cut {W} below the largest, {mode}"
        hits[k] = hits.get(k, 0) + int(v.view(np.uint32) == got or (v == 0 and np.uint32(got).view(np.float32) == 0))
print(len(rows36), "components")
for k, n in sorted(hits.items(), key=lambda kv: -kv[1])[:8]: print(f"  {n:6}  {k}")
