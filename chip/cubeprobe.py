r"""CUBE images on gfx1036: image_sample_lz dim:CUBE with a shader's coordinates (sc/2|ma| + 1.5, tc/2|ma| + 1.5, face id).
Run: python -E -P cubeprobe.py [batch...]   cases go to cases-cube\
  point   texel (face, x, y) as face*10000 + y*100 + x, places inside, at the edges and outside [1, 2], every face
  linear  random places over the whole face and near its edges and corners, R32F, sampler wrap off and on"""
import os, struct, sys, ctypes
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import igpu
import texprobe as T

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = os.path.join(HERE, "cases-cube"); os.makedirs(CASES, exist_ok=True)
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
 image_sample_lz v[4:7], v[10:12], s[16:23], s[24:27] dmask:0xf dim:SQ_RSRC_IMG_CUBE
 s_waitcnt vmcnt(0)
 global_store_dwordx4 v9, v[4:7], s[10:11]
'''


def code():
    old = igpu.TEMPLATE
    igpu.TEMPLATE = old.replace(" .amdhsa_user_sgpr_kernarg_segment_ptr 1\n", " .amdhsa_user_sgpr_kernarg_segment_ptr 1\n .amdhsa_system_sgpr_workgroup_id_x 1\n")
    try:
        return igpu.assemble(BODY, kargs=64, clamp=1, den32=0, den64=3)
    finally:
        igpu.TEMPLATE = old


def tsharp(base, w, fmt, faces=6):
    a = base >> 8
    d0 = a & 0xffffffff
    d1 = (a >> 32) & 0xff | (fmt & 0x1ff) << 20 | ((w - 1) & 3) << 30
    d2 = ((w - 1) >> 2) & 0xfff | ((w - 1) & 0xffff) << 14 | 1 << 31
    d3 = 4 | 5 << 3 | 6 << 6 | 7 << 9 | 11 << 28
    d4 = faces - 1
    return struct.pack("<8I", d0, d1, d2, d3, d4, 0, 0, 0)


def ssharp(clamp=2, linear=True, no_cube_wrap=0):
    f = 1 if linear else 0
    return struct.pack("<4I", clamp | clamp << 3 | clamp << 6 | no_cube_wrap << 28, 0xfff << 12, f << 20 | f << 22, 0)


def faces_r32f(w):
    pitch = (w * 4 + 255) // 256 * 256
    out = b""
    for f in range(6):
        for y in range(w):
            row = np.array([f * 10000 + y * 100 + x for x in range(w)], np.float32).tobytes()
            out += row + b"\0" * (pitch - len(row))
        out += b"\0" * ((-len(out)) % 256)
    return out


def run(name, texels, w, fmt, lanes, linear, clamp=2, no_cube_wrap=0, case=True, faces=6):
    n = (len(lanes) + 255) // 256 * 256
    lanes = list(lanes) + [(1.5, 1.5, 0.0)] * (n - len(lanes))
    img = bytes(texels)
    up = T.gpu.alloc(img)
    igpu._h.hipMemcpy(ctypes.c_void_p(T.BASE), up, ctypes.c_size_t(len(img)), 3)
    T.gpu.free(up)
    inp_b = b"".join(struct.pack("<fffI", u, v, f, 0) for u, v, f in lanes)
    inp = T.gpu.alloc(inp_b); out = T.gpu.alloc(b"\0" * (16 * n))
    k = struct.pack("<QQ", out.value, inp.value) + tsharp(T.BASE, w, fmt, faces) + ssharp(clamp, linear, no_cube_wrap)
    k = k + b"\0" * (64 - len(k))
    c = code()
    T.gpu.run(c, k, block=256, grid=n // 256)
    r = T.gpu.read(out, 16 * n)
    if case:
        for g in range(n // 256):
            igpu.write_case(os.path.join(CASES, f"cube-{name}-{g:02d}.case"), f"cube {name} group {g}", c, k, [[g]],
                            [(T.BASE, img), (inp.value, inp_b), (out.value, b"\0" * (16 * n))],
                            [(out.value + 16 * 256 * g, r[16 * 256 * g:16 * 256 * (g + 1)])], threads=(256, 1, 1), float_mode=0xC0, lane_bytes=16)
    T.gpu.free(inp); T.gpu.free(out)
    return np.frombuffer(r, dtype=np.uint32).reshape(-1, 4)[: len(lanes)]


def point_batch():
    w = 8
    tex = faces_r32f(w)
    lanes = []
    for f in range(6):
        for c in (0.9, 0.99, 1.0, 1.0 + 1 / 32, 1.5, 1.99, 2.0, 2.01, 2.5, 0.5, 3.1):
            for d in (1.0, 1.0 + 1 / 16 * 3, 1.5, 2.0 - 1 / 32):
                lanes += [(c, d, float(f)), (d, c, float(f))]
        for fid in (f + 0.4, f + 0.5, f + 0.6, f - 0.0):
            lanes.append((1.3, 1.7, fid))
    lanes += [(1.3, 1.7, x) for x in (-1.0, 6.0, 6.5, 7.0, 100.0, float("nan"))]
    run("point", tex, w, 22, lanes, False)
    run("point-nowrap", tex, w, 22, lanes, False, no_cube_wrap=1)


def linear_batch():
    rng = np.random.default_rng(11)
    w = 8
    tex = faces_r32f(w)
    lanes = []
    for f in range(6):
        lanes += [(float(np.float32(rng.uniform(1, 2))), float(np.float32(rng.uniform(1, 2))), float(f)) for _ in range(64)]
        # near edges and corners: within a texel of them
        e = lambda: float(np.float32(rng.choice([rng.uniform(1, 1 + 1 / w), rng.uniform(2 - 1 / w, 2)])))
        lanes += [(e(), float(np.float32(rng.uniform(1, 2))), float(f)) for _ in range(64)]
        lanes += [(float(np.float32(rng.uniform(1, 2))), e(), float(f)) for _ in range(64)]
        lanes += [(e(), e(), float(f)) for _ in range(64)]
    run("linear", tex, w, 22, lanes, True)
    run("linear-nowrap", tex, w, 22, lanes, True, no_cube_wrap=1)


def faces_of(w, fmt, rng):
    """random texels of R16F (13, finite, also tiny and large) or R8 unorm (1), faces of w rows on 256-byte pitch"""
    size = 2 if fmt == 13 else 1
    out = b""
    for f in range(6):
        for y in range(w):
            if fmt == 13:
                row = (rng.standard_normal(w) * np.exp2(rng.integers(-12, 8, w))).astype(np.float16).tobytes()
            else:
                row = rng.integers(0, 256, w, dtype=np.uint8).tobytes()
            out += row + b"\0" * (256 - len(row))
    return out


def formats_batch():
    """filtered cube samples of R16F and R8 unorm, corners included"""
    rng = np.random.default_rng(13)
    w = 8
    for fmt, name in ((13, "r16f"), (1, "r8")):
        tex = faces_of(w, fmt, rng)
        lanes = []
        for f in range(6):
            e = lambda: float(np.float32(rng.choice([rng.uniform(1, 1 + 1 / w), rng.uniform(2 - 1 / w, 2)])))
            lanes += [(float(np.float32(rng.uniform(1, 2))), float(np.float32(rng.uniform(1, 2))), float(f)) for _ in range(64)]
            lanes += [(e(), float(np.float32(rng.uniform(1, 2))), float(f)) for _ in range(64)]
            lanes += [(e(), e(), float(f)) for _ in range(128)]
        run(f"linear-{name}", tex, w, fmt, lanes, True)


BATCHES = {"point": point_batch, "linear": linear_batch, "formats": formats_batch}
if __name__ == "__main__":
    for b in sys.argv[1:] or BATCHES:
        BATCHES[b]()
        print("batch", b, "done")
