"""Single-input f32 maths on gfx1036: special values exactly, and the error (in last places) over ~1M spread inputs.
Run: python -E -P mathprobe.py [denorm_mode]  (numpy lives in the user site)
"""
import os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from igpu import Gpu, assemble

OPS = ["v_rcp_f32", "v_rcp_iflag_f32", "v_rsq_f32", "v_sqrt_f32", "v_exp_f32", "v_log_f32", "v_sin_f32", "v_cos_f32", "v_fract_f32"]
BODY = r'''
 s_load_dwordx2 s[10:11], s[0:1], 0x0
 s_load_dwordx2 s[12:13], s[0:1], 0x8
 s_lshl_b32 s2, s2, 7
 v_add_nc_u32_e32 v1, s2, v0
 v_lshlrev_b32_e32 v1, 2, v1
 s_waitcnt lgkmcnt(0)
 global_load_dword v2, v1, s[12:13]
 s_waitcnt vmcnt(0)
 {op}_e32 v3, v2
 global_store_dword v1, v3, s[10:11]
'''
# workgroup id x arrives in s2 when enabled; block = 128 lanes (4 waves of 32)
TEMPLATE_EXTRA = "\n .amdhsa_system_sgpr_workgroup_id_x 1\n"

SPECIAL = [0x00000000, 0x80000000, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000, 0x7f800001, 0x00000001, 0x80000001,
           0x007fffff, 0x807fffff, 0x00800000, 0x80800000, 0x3f800000, 0xbf800000, 0x40000000, 0x3e800000, 0x3f000000,
           0x3f400000, 0x7f7fffff, 0xff7fffff, 0x7f000000, 0x00400000, 0x43800000, 0x43800001, 0x4b000000, 0x4f000000,
           0xc3800000, 0x42fe0000, 0x43000000, 0xc3150000, 0xc3160000, 0x3e000000, 0x3dcccccd, 0x40490fdb, 0x3f7fffff,
           0x3f800001, 0x37800000, 0x33800000, 0xbe800000, 0xbf000000, 0xbf400000]


def kernel(op, den):
    import igpu
    old = igpu.TEMPLATE
    igpu.TEMPLATE = old.replace(" .amdhsa_user_sgpr_kernarg_segment_ptr 1\n", " .amdhsa_user_sgpr_kernarg_segment_ptr 1" + TEMPLATE_EXTRA)
    try:
        return assemble(BODY.format(op=op), kargs=16, den32=den, den64=den)
    finally:
        igpu.TEMPLATE = old


def truth(op, x):
    with np.errstate(all="ignore"):
        x = x.astype(np.float64)
        if op in ("v_rcp_f32", "v_rcp_iflag_f32"):
            return 1.0 / x
        if op == "v_rsq_f32":
            return 1.0 / np.sqrt(x)
        if op == "v_sqrt_f32":
            return np.sqrt(x)
        if op == "v_exp_f32":
            return np.exp2(x)
        if op == "v_log_f32":
            return np.log2(x)
        if op == "v_fract_f32":
            return x - np.floor(x)
        t = x - np.trunc(x)
        return np.sin(2 * np.pi * t) if op == "v_sin_f32" else np.cos(2 * np.pi * t)


def main():
    den = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    gpu = Gpu()
    k = np.arange(1 << 20, dtype=np.uint64)
    spread = ((k << 12) | ((k * 2654435761) & 0xfff)).astype(np.uint32)
    bits = np.concatenate([np.array(SPECIAL, dtype=np.uint32), spread])
    n = (len(bits) + 127) // 128 * 128
    bits = np.concatenate([bits, np.zeros(n - len(bits), np.uint32)])
    inp = gpu.alloc(bits.tobytes())
    out = gpu.alloc(b"\0" * (4 * n))
    print(f"device {gpu.name}; denorm mode {den}; {len(SPECIAL)} special + {1 << 20} spread inputs")
    for op in OPS:
        code = kernel(op, den)
        gpu.run(code, struct.pack("<QQ", out.value, inp.value), block=128, grid=n // 128)
        y = np.frombuffer(gpu.read(out, 4 * n), dtype=np.uint32)
        np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"math-{op}-d{den}.npy"), y)
        x = bits.view(np.float32)
        hw = y.view(np.float32).astype(np.float64)
        tr = truth(op, x)
        tr32 = tr.astype(np.float32)
        fin = np.isfinite(tr) & np.isfinite(hw) & (np.abs(tr) < 3.4e38)
        sp = np.spacing(np.abs(tr32[fin])).astype(np.float64)
        sp[sp == 0] = np.spacing(np.float32(0))
        err = np.abs(hw[fin] - tr[fin]) / sp
        exact = (y[fin] == tr32[fin].view(np.uint32)).mean()
        print(f"== {op}: finite {fin.sum()}, correctly rounded {100 * exact:.2f} %, max error {err.max():.3f} last places, "
              f"over 1: {(err > 1).sum()}, special-class mismatches vs double truth: "
              f"{int(((np.isnan(tr) != np.isnan(hw)) | (np.isinf(tr) != np.isinf(hw))).sum())}")
        for i, b in enumerate(SPECIAL):
            t = tr32[i].view(np.uint32) if not np.isnan(tr32[i]) else 0x7fc00000
            print(f"   {b:08x} ({x[i]!r:>14}) -> {y[i]:08x} ({y.view(np.float32)[i]!r})" + ("" if y[i] == t else f"   [truth rounded {t:08x}]"))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
