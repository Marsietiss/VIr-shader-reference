r"""TRANSLATOR-2: which arithmetic gives gfx1036's bilinear result, read from the cases of teximg.py (cases-img\tex-blend-*).
Each case: mem[0] = the image (rows on 256 bytes), mem[1] = (u, v) f32 pairs, out = 16 bytes a lane. Places by the
chip's rule (exact place to the nearest 1/256, ties to even; wrap). Prints, per format, how many lanes and components
each candidate formula gives bit for bit. Run: python -E -P blendfit.py"""
import glob, os, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FMT = {"r32f": ("<f", 4, 1), "rgba32f": ("<4f", 16, 4), "r16f": ("<e", 2, 1), "rgba16f": ("<4e", 8, 4), "rgba8": ("<4B", 4, 4), "r8": ("<B", 1, 1)}
W = H = 64


def parse(path):
    mem, out = [], []
    for line in open(path):
        k, *r = line.split()
        if k == "mem":
            mem.append((int(r[0], 16), bytes.fromhex(r[1]) if len(r) > 1 else b""))
        elif k == "out":
            out.append((int(r[0], 16), bytes.fromhex(r[1])))
    return mem, out


def place(u, n):
    x = (float(u) * n - 0.5) * 256.0
    f = float(np.round(x))  # numpy rounds half to even
    return int(np.floor(f / 256.0)), (f % 256.0) / 256.0


def texel(img, name, x, y):
    fmt, size, ch = FMT[name]
    x %= W; y %= H
    pitch = (W * size + 255) // 256 * 256
    v = struct.unpack_from(fmt, img, y * pitch + x * size)
    if name in ("rgba8", "r8"):
        v = tuple(np.float32(c / 255.0) for c in v)
    v = tuple(np.float32(c) for c in v)
    return v if ch == 4 else v * 4


def candidates(t00, t10, t01, t11, a, b):
    f = np.float32
    A, B = f(a), f(b)
    out = {}
    # exact sum, rounded once
    out["exact, rounded once"] = f((1 - a) * (1 - b) * float(t00) + a * (1 - b) * float(t10) + (1 - a) * b * float(t01) + a * b * float(t11))
    # lerps in f32: rows first, then columns, as t0 + w * (t1 - t0)
    with np.errstate(all="ignore"):
        r0 = f(t00 + A * f(t10 - t00)); r1 = f(t01 + A * f(t11 - t01))
        out["lerp x then y, t0 + w(t1-t0), f32"] = f(r0 + B * f(r1 - r0))
        c0 = f(t00 + B * f(t01 - t00)); c1 = f(t10 + B * f(t11 - t10))
        out["lerp y then x, t0 + w(t1-t0), f32"] = f(c0 + A * f(c1 - c0))
        # lerps as (1-w) t0 + w t1 in f32, no fma
        r0 = f(f(f(1 - A) * t00) + f(A * t10)); r1 = f(f(f(1 - A) * t01) + f(A * t11))
        out["lerp x then y, (1-w)t0 + w t1, f32"] = f(f(f(1 - B) * r0) + f(B * r1))
        # the same with fused multiply-adds (each sum of two products, the second fused)
        r0 = f(float(f(f(1 - A) * t00)) + a * float(t10)); r1 = f(float(f(f(1 - A) * t01)) + a * float(t11))
        out["lerp x then y, fma, f32"] = f(float(f(f(1 - B) * r0)) + b * float(r1))
        # four weights in f32, summed in order 00 10 01 11, products rounded
        w = [f(f(1 - A) * f(1 - B)), f(A * f(1 - B)), f(f(1 - A) * B), f(A * B)]
        s = f(0)
        for wi, ti in zip(w, (t00, t10, t01, t11)):
            s = f(s + f(wi * ti))
        out["four weights, products rounded, sum 00 10 01 11"] = s
        # same, fused chain
        s = f(float(w[0]) * float(t00))
        for wi, ti in zip(w[1:], (t10, t01, t11)):
            s = f(float(s) + float(wi) * float(ti))
        out["four weights, fused chain 00 10 01 11"] = s
        # weights exact (8.8 products are exact in f32), sum in f64 pairs then f32
        s = f(f(float(w[0]) * float(t00) + float(w[1]) * float(t10)) + f(float(w[2]) * float(t01) + float(w[3]) * float(t11)))
        out["four exact products, pairs (00+10) + (01+11)"] = s
        s = f(f(float(w[0]) * float(t00) + float(w[2]) * float(t01)) + f(float(w[1]) * float(t10) + float(w[3]) * float(t11)))
        out["four exact products, pairs (00+01) + (10+11)"] = s
    return out


def main():
    for name in FMT:
        for special in ("", "-special"):
            files = sorted(glob.glob(os.path.join(HERE, "cases-img", f"tex-blend-{name}{special}-*.case")))
            if not files:
                continue
            hits, total, miss = {}, 0, []
            for p in files:
                mem, out = parse(p)
                # (mem: the kernel's arguments, the image, the coordinates of the whole run, the results; out: this group's)
                img, coords, chip = mem[1][1], mem[2][1], out[0][1]
                first = (out[0][0] - mem[3][0]) // 16
                for lane in range(len(chip) // 16):
                    u, v = struct.unpack_from("<ff", coords, 8 * (first + lane))
                    got = struct.unpack_from("<4I", chip, 16 * lane)
                    (x0, a), (y0, b) = place(u, W), place(v, H)
                    t = [texel(img, name, x0 + dx, y0 + dy) for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1))]
                    for c in range(4 if FMT[name][2] == 4 else 1):
                        total += 1
                        for k, val in candidates(t[0][c], t[1][c], t[2][c], t[3][c], a, b).items():
                            same = np.float32(val).view(np.uint32) == got[c] or (np.isnan(val) and np.isnan(np.uint32(got[c]).view(np.float32)))
                            hits[k] = hits.get(k, 0) + int(bool(same))
            print(f"{name}{special}: {total} components")
            for k, n in sorted(hits.items(), key=lambda kv: -kv[1]):
                print(f"  {n:6}  {k}")


if __name__ == "__main__":
    main()
