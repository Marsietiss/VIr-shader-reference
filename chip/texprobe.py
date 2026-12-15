"""Image sampling on gfx1036 with one-level LINEAR 2D images (the kind the reference knows), cases for the model.
Run: python -E -P texprobe.py"""
import os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import igpu
from igpu import Gpu, assemble, write_case

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = os.path.join(HERE, "cases"); os.makedirs(CASES, exist_ok=True)
BODY = r'''
 s_load_dwordx2 s[10:11], s[0:1], 0x0
 s_load_dwordx2 s[12:13], s[0:1], 0x8
 s_load_dwordx8 s[16:23], s[0:1], 0x10
 s_load_dwordx4 s[24:27], s[0:1], 0x30
 s_lshl_b32 s2, s2, 8
 v_add_nc_u32_e32 v1, s2, v0
 v_lshlrev_b32_e32 v8, 3, v1
 v_lshlrev_b32_e32 v9, 4, v1
 v_mov_b32_e32 v4, 0xdeadbeef
 v_mov_b32_e32 v5, 0xdeadbeef
 v_mov_b32_e32 v6, 0xdeadbeef
 v_mov_b32_e32 v7, 0xdeadbeef
 s_waitcnt lgkmcnt(0)
 global_load_dwordx2 v[2:3], v8, s[12:13]
 s_waitcnt vmcnt(0)
 {instr}
 s_waitcnt vmcnt(0)
 global_store_dwordx4 v9, v[4:7], s[10:11]
'''
SAMPLE = "image_sample_lz v[4:7], v[2:3], s[16:23], s[24:27] dmask:0xf dim:SQ_RSRC_IMG_2D"
GATHER = "image_gather4_lz v[4:7], v[2:3], s[16:23], s[24:27] dmask:0x1 dim:SQ_RSRC_IMG_2D"


def tsharp(base, w, h, fmt, sel=(4, 5, 6, 7)):
    assert base % 256 == 0
    a = base >> 8
    d0 = a & 0xffffffff
    d1 = (a >> 32) & 0xff | (fmt & 0x1ff) << 20 | ((w - 1) & 3) << 30
    d2 = ((w - 1) >> 2) & 0xfff | ((h - 1) & 0xffff) << 14 | 1 << 31
    d3 = sel[0] | sel[1] << 3 | sel[2] << 6 | sel[3] << 9 | 9 << 28
    return struct.pack("<8I", d0, d1, d2, d3, 0, 0, 0, 0)


def ssharp(clamp=2, linear=True):
    f = 1 if linear else 0
    return struct.pack("<4I", clamp | clamp << 3 | clamp << 6, 0xfff << 12, f << 20 | f << 22, 0)


def code(instr):
    old = igpu.TEMPLATE
    igpu.TEMPLATE = old.replace(" .amdhsa_user_sgpr_kernarg_segment_ptr 1\n", " .amdhsa_user_sgpr_kernarg_segment_ptr 1\n .amdhsa_system_sgpr_workgroup_id_x 1\n")
    try:
        return assemble(BODY.format(instr=instr), kargs=64, clamp=1, den32=0, den64=3)
    finally:
        igpu.TEMPLATE = old


gpu = Gpu()
IMG = gpu.alloc(b"\0" * (1 << 20))
BASE = (IMG.value + 255) // 256 * 256


def run(name, instr, texels, w, h, fmt, coords, clamp=2, linear=True, rowbytes=None, case=True):
    """texels: bytes laid out row by row with rowbytes per row (default: width*size padded to 256)."""
    n = (len(coords) + 255) // 256 * 256
    coords = list(coords) + [(0.0, 0.0)] * (n - len(coords))
    img = bytes(texels)
    gpu_img = img + b"\0" * ((1 << 20) - (BASE - IMG.value) - len(img))
    import ctypes
    ctypes.memmove(ctypes.c_void_p(0), b"", 0)  # noqa: keep ctypes imported
    up = gpu.alloc(img)
    igpu._h.hipMemcpy(ctypes.c_void_p(BASE), up, ctypes.c_size_t(len(img)), 3)
    gpu.free(up)
    inp_b = b"".join(struct.pack("<ff", u, v) for u, v in coords)
    inp = gpu.alloc(inp_b); out = gpu.alloc(b"\0" * (16 * n))
    k = struct.pack("<QQ", out.value, inp.value) + tsharp(BASE, w, h, fmt) + ssharp(clamp, linear) + b"\0" * 0
    k = k + b"\0" * (64 - len(k))
    c = code(instr)
    gpu.run(c, k, block=256, grid=n // 256)
    r = gpu.read(out, 16 * n)
    if case:
        for g in range(n // 256):
            write_case(os.path.join(CASES, f"tex-{name}-{g:02d}.case"), f"tex {name} group {g}", c, k, [[g]],
                       [(BASE, img), (inp.value, inp_b), (out.value, b"\0" * (16 * n))],
                       [(out.value + 16 * 256 * g, r[16 * 256 * g:16 * 256 * (g + 1)])], threads=(256, 1, 1), float_mode=0xC0, lane_bytes=16)
    gpu.free(inp); gpu.free(out)
    return np.frombuffer(r, dtype=np.uint32).reshape(-1, 4)[: len(coords)]


def main():
    print("device", gpu.name)
    # A. bilinear weights: R32_FLOAT 64x4, texel x has value x (rows equal); u steps of 1/64 texel between centres 10 and 11
    W, H = 64, 4
    tex = np.tile(np.arange(W, dtype=np.float32), H).tobytes()  # rows of 256 bytes exactly
    us = [(10.5 + s / 64.0) / W for s in range(65)]
    r = run("bilinear", SAMPLE, tex, W, H, 22, [(u, 0.5 / H) for u in us])
    f = r[:, 0].view(np.float32)
    frac = f[:65] - 10.0
    steps = sorted(set(np.round(frac * 256, 3)))
    print("A bilinear R32F: sample - 10 at u = centre10 + s/64 texel, s=0..64:")
    print("   ", " ".join(f"{x:.6f}" for x in frac[:65:4]))
    print(f"    distinct weights: {len(set(frac.tolist()))}; weight x256: {steps[:20]}")
    # finer: 1/1024 of a texel near 0.5
    us2 = [(10.5 + 0.5 + s / 4096.0) / W for s in range(-32, 33)]
    r2 = run("bilinear-fine", SAMPLE, tex, W, H, 22, [(u, 0.5 / H) for u in us2])
    f2 = r2[:, 0].view(np.float32) - 10.0
    print("    around weight 0.5 in 1/4096 texel steps:", sorted(set(np.round(f2, 7).tolist())))
    # B. point sample on texel edges: u = k/W exactly and one float step either side
    pts = []
    for kx in (1, 2, 10, 63):
        e = np.float32(kx / W)
        pts += [(float(np.nextafter(e, np.float32(0))), 0.5 / H), (float(e), 0.5 / H), (float(np.nextafter(e, np.float32(1))), 0.5 / H)]
    r3 = run("point-edges", SAMPLE, tex, W, H, 22, pts, linear=False)
    print("B point sample at edge k/W (below, at, above):", [int(v) for v in r3[:, 0].view(np.float32)])
    # C. UNORM8 to float: RGBA8 64x4 image, texel (x,y) channel c = (4*(64*y+x)+c) & 255: point samples at centres
    W8, H8 = 64, 4
    t8 = bytes((i & 255) for i in range(W8 * H8 * 4))
    cen = [((x + 0.5) / W8, (y + 0.5) / H8) for y in range(H8) for x in range(W8)]
    r4 = run("unorm8", SAMPLE, t8, W8, H8, 56, cen, linear=False)
    got = r4.view(np.float32)
    want = (np.arange(W8 * H8 * 4) & 255).reshape(-1, 4).astype(np.float64) / 255.0
    exact = (got == want.astype(np.float32)).mean()
    print(f"C unorm8 -> f32: correctly rounded {100 * exact:.2f} % of {got.size}; max diff {np.abs(got - want).max():.3e}")
    # D. gather order on R32F 64x4 where texel (x, y) = 100*y + x, at the corner between (10,1),(11,1),(10,2),(11,2)
    tg = (np.add.outer(100 * np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32))).astype(np.float32).tobytes()
    r5 = run("gather", GATHER, tg, W, H, 22, [(11.0 / W, 2.0 / H), (11.2 / W, 1.7 / H)])
    print("D gather4 at the corner of texels x10-11, y1-2 (X Y Z W):", r5[:2].view(np.float32).tolist())
    # E. row pitch of a narrow image: RGBA8 4x4, rows packed (16 bytes) vs padded to 256: which rows does the chip read?
    t_packed = bytes((16 * y + i) & 255 for y in range(4) for i in range(16))
    r6 = run("pitch-packed", SAMPLE, t_packed + b"\0" * 1024, 4, 4, 56, [(0.125, (y + 0.5) / 4) for y in range(4)], linear=False)
    print("E 4x4 RGBA8 packed rows: texel (0,y) read as bytes", [[int(round(c * 255)) for c in row] for row in r6[:4].view(np.float32)])
    t_pad = b"".join(bytes((16 * y + i) & 255 for i in range(16)) + b"\0" * 240 for y in range(4))
    r7 = run("pitch-256", SAMPLE, t_pad, 4, 4, 56, [(0.125, (y + 0.5) / 4) for y in range(4)], linear=False)
    print("  4x4 RGBA8 rows on 256: texel (0,y) read as bytes", [[int(round(c * 255)) for c in row] for row in r7[:4].view(np.float32)])
    # F. clamp modes at u outside [0,1]: wrap 0, mirror 1, clamp 2
    for cl in (0, 1, 2):
        rr = run(f"clamp{cl}", SAMPLE, tex, W, H, 22, [(u, 0.5 / H) for u in (-0.3 / W, 1.0 + 0.3 / W, 1.5, -1.5)], clamp=cl, linear=False)
        print(f"F clamp {cl}: u = -0.3 texel, 1 + 0.3 texel, 1.5, -1.5 ->", rr[:4, 0].view(np.float32).tolist())


if __name__ == "__main__":
    main()
