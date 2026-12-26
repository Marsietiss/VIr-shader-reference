r"""image atomics on gfx1036 (R32 uint/sint 2D, unorm places): the image after, and with glc the value before.
Run: python -E -P atomprobe.py   cases go to cases-atom\ (one group of 256 lanes each; the image is an output too)"""
import os, struct, sys, ctypes
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import igpu
import texprobe as T

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = os.path.join(HERE, "cases-atom"); os.makedirs(CASES, exist_ok=True)
BODY = r'''
 s_load_dwordx2 s[10:11], s[0:1], 0x0
 s_load_dwordx2 s[12:13], s[0:1], 0x8
 s_load_dwordx8 s[16:23], s[0:1], 0x10
 v_lshlrev_b32_e32 v9, 4, v0
 v_mov_b32_e32 v13, 0xdeadbeef
 s_waitcnt lgkmcnt(0)
 global_load_dwordx4 v[10:13], v9, s[12:13]
 s_waitcnt vmcnt(0)
 {instr}
 s_waitcnt vmcnt(0)
 global_store_dwordx4 v9, v[10:13], s[10:11]
'''


def code(instr):
    return igpu.assemble(BODY.format(instr=instr), kargs=64, clamp=1, den32=0, den64=3)


def run(name, op, fmt, w, h, init, lanes, glc):
    """lanes: (x, y, data, compare) per lane: 256 (eight waves, which race) or 32 (one wave)."""
    n = len(lanes); assert n in (32, 256)
    pitch = (w * 4 + 255) // 256 * 256
    img = b"".join(np.array(init[y * w:(y + 1) * w], np.uint32).tobytes() + b"\0" * (pitch - 4 * w) for y in range(h))
    up = T.gpu.alloc(img)
    igpu._h.hipMemcpy(ctypes.c_void_p(T.BASE), up, ctypes.c_size_t(len(img)), 3)
    T.gpu.free(up)
    inp_b = b"".join(struct.pack("<4I", x & 0xffffffff, y & 0xffffffff, d, c) for x, y, d, c in lanes)
    inp = T.gpu.alloc(inp_b); out = T.gpu.alloc(b"\0" * 4096)
    k = struct.pack("<QQ", out.value, inp.value) + T.tsharp(T.BASE, w, h, fmt)
    k = k + b"\0" * (64 - len(k))
    data = "v[12:13]" if op == "cmpswap" else "v12"
    instr = f"image_atomic_{op} {data}, v[10:11], s[16:23] dmask:{'0x3' if op == 'cmpswap' else '0x1'} dim:SQ_RSRC_IMG_2D unorm{' glc' if glc else ''}"
    c = code(instr)
    T.gpu.run(c, k, block=n, grid=1)
    r = T.gpu.read(out, 4096)
    back = ctypes.create_string_buffer(len(img))
    igpu._h.hipMemcpy(back, ctypes.c_void_p(T.BASE), ctypes.c_size_t(len(img)), 2)
    after = back.raw
    igpu.write_case(os.path.join(CASES, f"atom-{name}.case"), f"atom {name}", c, k, [[0]],
                    [(T.BASE, img), (inp.value, inp_b), (out.value, b"\0" * 4096)],
                    [(out.value, r[:16 * n]), (T.BASE, after)], threads=(n, 1, 1), float_mode=0xC0, lane_bytes=16)
    T.gpu.free(inp); T.gpu.free(out)
    return np.frombuffer(r, np.uint32).reshape(-1, 4), np.frombuffer(after, np.uint32)


def batch():
    rng = np.random.default_rng(5)
    w, h = 16, 4
    init = [int(x) for x in rng.integers(0, 1 << 32, w * h, dtype=np.uint64)]
    # in bounds, many lanes on few texels, out of bounds on each side, a huge place
    xs = [int(x) for x in rng.integers(0, w, 192)] + [w, w + 1, -1, 1000, 0x7fffffff, -0x80000000, 0, 3] * 8
    ys = [int(y) for y in rng.integers(0, h, 192)] + [0, 1, 2, h, -1, 0, 1000, 2] * 8
    ds = [int(d) for d in rng.integers(0, 1 << 32, 256, dtype=np.uint64)]
    cs = [init[(y % h) * w + (x % w)] if (i % 3 == 0) else int(rng.integers(0, 1 << 32, dtype=np.uint64)) for i, (x, y) in enumerate(zip(xs, ys))]
    lanes = list(zip(xs, ys, ds, cs))
    # lanes of one texel: the order is the chip's, so only or/and/xor/add/umax/umin can be compared there
    for op in ("or", "and", "xor", "add", "umax", "smin", "swap", "cmpswap", "inc", "dec"):
        for glc in (False, True):
            for fmt in (20, 21):
                run(f"{op}-f{fmt}{'-glc' if glc else ''}", op, fmt, w, h, init, lanes, glc)


def wave_batch():
    """One wave: the order of lanes on one texel, and what glc gives outside."""
    rng = np.random.default_rng(9)
    w, h = 16, 4
    init = [int(x) for x in rng.integers(0, 1 << 32, w * h, dtype=np.uint64)]
    xs = [3] * 12 + [5, 5, 5, 5] + [int(x) for x in rng.integers(0, w, 8)] + [w, -1, 1000, 3, 7, 0x7fffffff, 2, 3]
    ys = [1] * 12 + [2, 2, 2, 2] + [int(y) for y in rng.integers(0, h, 8)] + [0, 1, 1, h, -1, 0, 1000, 1]
    ds = [int(d) for d in rng.integers(0, 1 << 32, 32, dtype=np.uint64)]
    ds[:12] = [1 << k for k in range(12)]
    cs = [int(c) for c in rng.integers(0, 1 << 32, 32, dtype=np.uint64)]
    cs[0] = init[1 * w + 3]
    lanes = list(zip(xs, ys, ds, cs))
    for op in ("or", "and", "xor", "add", "umax", "smin", "swap", "cmpswap", "inc", "dec"):
        for glc in (False, True):
            for fmt in (20, 21):
                run(f"wave-{op}-f{fmt}{'-glc' if glc else ''}", op, fmt, w, h, init, lanes, glc)


if __name__ == "__main__":
    for b in sys.argv[1:] or ["eight", "wave"]:
        (batch if b == "eight" else wave_batch)()
    print("done")
