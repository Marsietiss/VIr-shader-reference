"""Images by any descriptor on gfx1036: mip levels, tilings, sRGB, shared exponents, block compression, array views.
`run` puts an image's bytes and up to eight dwords a lane to one image instruction and can keep the answer as a case;
the batches are in viewcases.py. Work script, like the others here."""
import ctypes, os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import igpu
from igpu import Gpu, assemble, write_case

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = os.environ.get("VIEW_CASES", os.path.join(HERE, "cases-view"))
BODY = r'''
 s_load_dwordx4 s[8:11], s[0:1], 0x0
 s_load_dwordx8 s[16:23], s[0:1], 0x10
 s_load_dwordx4 s[24:27], s[0:1], 0x30
 s_lshl_b32 s2, s2, 8
 v_add_nc_u32_e32 v1, s2, v0
 v_lshlrev_b32_e32 v18, 5, v1
 v_lshlrev_b32_e32 v19, 4, v1
 v_mov_b32_e32 v12, 0xdeadbeef
 v_mov_b32_e32 v13, 0xdeadbeef
 v_mov_b32_e32 v14, 0xdeadbeef
 v_mov_b32_e32 v15, 0xdeadbeef
 s_waitcnt lgkmcnt(0)
 global_load_dwordx4 v[2:5], v18, s[10:11]
 global_load_dwordx4 v[6:9], v18, s[10:11] offset:16
 s_waitcnt vmcnt(0)
 {instr}
 s_waitcnt vmcnt(0)
 global_store_dwordx4 v19, v[12:15], s[8:9]
'''
TYPES = {"1D": 8, "2D": 9, "3D": 10, "CUBE": 11, "2D_ARRAY": 13}
SIZE = 48 << 20
gpu = None


def start():
    global gpu, BASE
    if gpu is None:
        gpu = Gpu()
        p = ctypes.c_void_p(); igpu.ck("malloc", igpu._h.hipMalloc(ctypes.byref(p), ctypes.c_size_t(SIZE + (1 << 16))))
        BASE = (p.value + 0xffff) >> 16 << 16  # (a 64 KB block begins on 64 KB)
    return gpu


def op(name, regs, dim="2D", more="", dmask=0xf, sampler=None):
    """An image instruction with its first `regs` input dwords as its addresses and the answer in v12 on."""
    s = ", s[24:27]" if (sampler if sampler is not None else "sample" in name or "gather" in name or "lod" in name) else ""
    a = f"v[2:{1 + regs}]" if regs > 1 else "v2"
    return f"{name} v[12:{11 + (4 if 'gather' in name else bin(dmask).count('1'))}], {a}, s[16:23]{s} dmask:{dmask:#x} dim:SQ_RSRC_IMG_{dim} {more}".replace("v[12:12]", "v12")


def tsharp(w, h, fmt, depth=1, kind="2D", mode=0, base_level=0, last_level=0, levels=1, base_layer=0, sel=(4, 5, 6, 7), min_lod=0, base=None):
    """depth: of a 3-D image, else the last layer + 1; levels: all the image has (what a view leaves out counts)."""
    a = (BASE if base is None else base) >> 8
    return [a & 0xffffffff, a >> 32 & 0xff | (min_lod & 0xfff) << 8 | (fmt & 0x1ff) << 20 | ((w - 1) & 3) << 30,
            (w - 1) >> 2 & 0xfff | ((h - 1) & 0x3fff) << 14 | 1 << 31,
            sel[0] | sel[1] << 3 | sel[2] << 6 | sel[3] << 9 | base_level << 12 | last_level << 16 | mode << 20 | TYPES[kind] << 28,
            depth - 1 | base_layer << 16, (levels - 1) << 4, 0, 0]


def ssharp(clamp=2, linear=True, mip=0, bias=0, lo=0, hi=0xfff, compare=0, mag=None, ratio=0, mode=0, border=0, both=None):
    f = both if both is not None else 1 if linear else 0
    m = f if mag is None else mag
    return [clamp | clamp << 3 | clamp << 6 | ratio << 9 | compare << 12 | mode << 29, lo | hi << 12, (bias & 0x3fff) | m << 20 | f << 22 | mip << 26, border << 30]


_codes = {}


def code(instr):
    if instr not in _codes:
        old = igpu.TEMPLATE
        igpu.TEMPLATE = old.replace(" .amdhsa_user_sgpr_kernarg_segment_ptr 1\n", " .amdhsa_user_sgpr_kernarg_segment_ptr 1\n .amdhsa_system_sgpr_workgroup_id_x 1\n")
        try:
            _codes[instr] = assemble(BODY.format(instr=instr), kargs=64, clamp=1, den32=0, den64=3)
        finally:
            igpu.TEMPLATE = old
    return _codes[instr]


_image = None


class Fill:
    """An image of made-up dwords, which a case names by its length, seed and masks alone (src/cases.rs `fill`)."""
    def __init__(self, size, seed, keep=0xffffffff, put=0):
        self.size, self.seed, self.keep, self.put = size, seed, keep, put

    def __bytes__(self):
        h = (np.arange((self.size + 3) // 4, dtype=np.uint32) + np.uint32(self.seed)) * np.uint32(0x9e3779b1)
        h = (h ^ h >> np.uint32(15)) * np.uint32(0x85ebca6b)
        return ((h ^ h >> np.uint32(13)) & np.uint32(self.keep) | np.uint32(self.put)).tobytes()[: self.size]


def run(name, instr, image, t, s, regs, case=False, groups=None):
    """regs: (lanes, up to 8) numbers, floats or whole ones by their dtype. Gives (lanes, 4) dwords.
    case: keeps the answer, `groups` of 256 lanes of it (all without)."""
    global _image
    start()
    regs = np.asarray(regs)
    regs = regs.astype(np.float32).view(np.uint32) if regs.dtype.kind == "f" else regs.astype(np.int64).astype(np.uint32)
    lanes = len(regs); n = (lanes + 255) // 256 * 256
    full = np.zeros((n, 8), np.uint32); full[:lanes, :regs.shape[1]] = regs
    made, image = image, bytes(image); assert len(image) <= SIZE
    if _image != image:
        igpu.ck("up", igpu._h.hipMemcpy(ctypes.c_void_p(BASE), image, ctypes.c_size_t(len(image)), 1)); _image = image
    inp = gpu.alloc(full.tobytes()); out = gpu.alloc(b"\0" * (16 * n))
    k = struct.pack("<QQ8I4I", out.value, inp.value, *t, *s)
    gpu.run(code(instr), k, block=256, grid=n // 256)
    r = gpu.read(out, 16 * n)
    if case:
        os.makedirs(CASES, exist_ok=True)
        for g in range(n // 256)[:groups]:
            path = os.path.join(CASES, f"{name}-{g:02d}.case")
            fill = isinstance(made, Fill)
            write_case(path, f"{name} group {g}", code(instr), k, [[0]],
                       ([] if fill else [(BASE, image)]) + [(inp.value, full[256 * g:256 * (g + 1)].tobytes()), (out.value, b"\0" * 4096)],
                       [(out.value, r[4096 * g:4096 * (g + 1)])], threads=(256, 1, 1), float_mode=0xC0, lane_bytes=16)
            if fill:
                with open(path, "a") as f:
                    f.write(f"fill {BASE:x} {made.size} {made.seed} {made.keep:x} {made.put:x}\n")
    gpu.free(inp); gpu.free(out)
    return np.frombuffer(r, np.uint32).reshape(-1, 4)[:lanes]
