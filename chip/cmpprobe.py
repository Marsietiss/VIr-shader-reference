r"""image_sample_c_lz on gfx1036: the compare value against each texel, every compare function, point and linear.
Run: python -E -P cmpprobe.py [batch...]   cases go to cases-cmp\
  point   every (ref, texel) pair of special and near values, 8 functions, formats R32F, R16 unorm, R8 unorm
  linear  random places and refs, PCF weights, functions LESS and GEQUAL
  mask    dmask 0x1 and 0xf: where the result lands"""
import os, struct, sys, ctypes
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import igpu
import texprobe as T

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = os.path.join(HERE, "cases-cmp"); os.makedirs(CASES, exist_ok=True)
BODY = r'''
 s_load_dwordx2 s[10:11], s[0:1], 0x0
 s_load_dwordx2 s[12:13], s[0:1], 0x8
 s_load_dwordx8 s[16:23], s[0:1], 0x10
 s_load_dwordx4 s[24:27], s[0:1], 0x30
 s_lshl_b32 s2, s2, 8
 v_add_nc_u32_e32 v1, s2, v0
 v_lshlrev_b32_e32 v9, 4, v1
 v_mov_b32_e32 v4, 0xdeadbeef
 v_mov_b32_e32 v5, 0xdeadbeef
 v_mov_b32_e32 v6, 0xdeadbeef
 v_mov_b32_e32 v7, 0xdeadbeef
 s_waitcnt lgkmcnt(0)
 global_load_dwordx3 v[10:12], v9, s[12:13]
 s_waitcnt vmcnt(0)
 image_sample_c_lz {data}, v[10:12], s[16:23], s[24:27] dmask:{mask} dim:SQ_RSRC_IMG_2D
 s_waitcnt vmcnt(0)
 global_store_dwordx4 v9, v[4:7], s[10:11]
'''


def code(mask):
    old = igpu.TEMPLATE
    igpu.TEMPLATE = old.replace(" .amdhsa_user_sgpr_kernarg_segment_ptr 1\n", " .amdhsa_user_sgpr_kernarg_segment_ptr 1\n .amdhsa_system_sgpr_workgroup_id_x 1\n")
    try:
        return igpu.assemble(BODY.format(mask=mask, data='v[4:%d]' % (3 + bin(int(mask, 16)).count('1'))), kargs=64, clamp=1, den32=0, den64=3)
    finally:
        igpu.TEMPLATE = old


def ssharp(func, linear, clamp=2):
    f = 1 if linear else 0
    return struct.pack("<4I", clamp | clamp << 3 | clamp << 6 | func << 12, 0xfff << 12, f << 20 | f << 22, 0)


def run(name, texels, w, h, fmt, lanes, func, linear, mask="0xf", case=True, sel=(4, 5, 6, 7)):
    """lanes: (ref, u, v) per lane."""
    n = (len(lanes) + 255) // 256 * 256
    lanes = list(lanes) + [(0.0, 0.5, 0.5)] * (n - len(lanes))
    img = bytes(texels)
    up = T.gpu.alloc(img)
    igpu._h.hipMemcpy(ctypes.c_void_p(T.BASE), up, ctypes.c_size_t(len(img)), 3)
    T.gpu.free(up)
    inp_b = b"".join(struct.pack("<fffI", r, u, v, 0) for r, u, v in lanes)
    inp = T.gpu.alloc(inp_b); out = T.gpu.alloc(b"\0" * (16 * n))
    k = struct.pack("<QQ", out.value, inp.value) + T.tsharp(T.BASE, w, h, fmt, sel) + ssharp(func, linear)
    k = k + b"\0" * (64 - len(k))
    c = code(mask)
    T.gpu.run(c, k, block=256, grid=n // 256)
    r = T.gpu.read(out, 16 * n)
    if case:
        for g in range(n // 256):
            igpu.write_case(os.path.join(CASES, f"cmp-{name}-{g:02d}.case"), f"cmp {name} group {g}", c, k, [[g]],
                            [(T.BASE, img), (inp.value, inp_b), (out.value, b"\0" * (16 * n))],
                            [(out.value + 16 * 256 * g, r[16 * 256 * g:16 * 256 * (g + 1)])], threads=(256, 1, 1), float_mode=0xC0, lane_bytes=16)
    T.gpu.free(inp); T.gpu.free(out)
    return np.frombuffer(r, dtype=np.uint32).reshape(-1, 4)[: len(lanes)]


def padded_rows(data, row_bytes, h):
    pitch = (row_bytes + 255) // 256 * 256
    return b"".join(data[y * row_bytes:(y + 1) * row_bytes] + b"\0" * (pitch - row_bytes) for y in range(h))


def f32(x):
    return float(np.float32(x))


NEXT = lambda x, d: float(np.nextafter(np.float32(x), np.float32(d)))
F_TEX = [0.0, -0.0, 0.25, 0.5, 1.0, -0.5, 2.0, float("nan"), float("inf"), float("-inf"), 1e-40, NEXT(0.5, 1), NEXT(0.5, 0), 0.75, 1.5, 0.1]
REFS = [0.0, -0.0, 0.25, 0.5, 1.0, -0.5, 2.0, float("nan"), float("inf"), float("-inf"), 1e-40, NEXT(0.5, 1), NEXT(0.5, 0),
        0.75, 1.5, 0.1, NEXT(1.0, 2), NEXT(0.0, -1), 1 / 3, 0.2, 0.6, 0.3, 0.7, 0.9]


def tex_of(fmt, w=16, h=4):
    if fmt == 22:
        row = np.array(F_TEX, np.float32).tobytes()
        vals = F_TEX
    elif fmt == 7:  # R16 unorm
        q = [0, 0, 16384, 32768, 65535, 1, 65534, 32767, 21845, 43690, 13107, 52428, 6554, 49152, 100, 65000]
        row = np.array(q, np.uint16).tobytes(); vals = [x / 65535 for x in q]
    else:  # R8 unorm
        q = [0, 0, 64, 128, 255, 1, 254, 127, 85, 170, 51, 204, 26, 192, 3, 250]
        row = np.array(q, np.uint8).tobytes(); vals = [x / 255 for x in q]
    return padded_rows(row * h, len(row), h) if len(row) % 256 else row * h, vals


def point_batch():
    for fmt in (22, 7, 1):
        tex, _ = tex_of(fmt)
        lanes = [(r, (i + 0.5) / 16, 0.5 / 4) for r in REFS for i in range(16)]
        for func in range(8):
            run(f"point-f{fmt}-fn{func}", tex, 16, 4, fmt, lanes, func, False)


def linear_batch():
    rng = np.random.default_rng(7)
    for fmt in (22, 7):
        w, h = 16, 4
        vals = rng.uniform(0, 1, w * h).astype(np.float32)
        if fmt == 22:
            tex = vals.tobytes()
        else:
            tex = padded_rows(np.round(vals * 65535).astype(np.uint16).tobytes(), 32, h)
        lanes = [(f32(rng.uniform(0, 1)), f32(rng.uniform(0, 1)), f32(rng.uniform(0, 1))) for _ in range(768)]
        # refs equal to a texel: the compare's own edge under a filter
        lanes += [(float(vals[rng.integers(0, w * h)]) if fmt == 22 else 0.5, f32(rng.uniform(0, 1)), f32(rng.uniform(0, 1))) for _ in range(256)]
        for func in (1, 6):
            run(f"linear-f{fmt}-fn{func}", tex, w, h, fmt, lanes, func, True)


def mask_batch():
    tex, _ = tex_of(22)
    lanes = [(r, (i + 0.5) / 16, 0.5 / 4) for r in REFS[:16] for i in range(16)]
    for m in ("0x1", "0x2", "0x9", "0xf"):
        run(f"mask{m}", tex, 16, 4, 22, lanes, 3, False, mask=m)


def select_batch():
    tex, _ = tex_of(22)
    lanes = [(r, (i + 0.5) / 16, 0.5 / 4) for r in REFS[:16] for i in range(16)]
    for sel in ((4, 0, 1, 4), (0, 4, 1, 0), (1, 1, 1, 1), (0, 0, 0, 0)):
        run("sel" + "".join(map(str, sel)), tex, 16, 4, 22, lanes, 1, False, sel=sel)
    t2 = np.array([[a, b] for a, b in zip(C_A, C_B)], np.float32).tobytes()
    lanes = [(r, (i + 0.5) / 16, 0.5 / 4) for r in REFS[:16] for i in range(16)]
    for sel in ((4, 5, 6, 7), (5, 4, 0, 1)):
        run("rg32f-sel" + "".join(map(str, sel)), t2 * 4, 16, 4, 64, lanes, 1, False, sel=sel)


C_A = [0.0, 0.25, 0.5, 1.0, 0.75, 2.0, -1.0, 0.6, 0.4, 0.5, 0.1, 0.9, 0.3, 0.7, 0.55, 0.45]
C_B = [1.0, 0.75, 0.5, 0.0, 0.25, -1.0, 2.0, 0.4, 0.6, 0.6, 0.9, 0.1, 0.7, 0.3, 0.45, 0.55]

BATCHES = {"point": point_batch, "linear": linear_batch, "mask": mask_batch, "select": select_batch}
if __name__ == "__main__":
    for b in sys.argv[1:] or BATCHES:
        BATCHES[b]()
        print("batch", b, "done")
