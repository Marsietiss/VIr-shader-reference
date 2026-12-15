"""All 65,536 halves through the f16 unary maths on gfx1036, in the title's FLOAT_MODE 0xC0 (f32 denormals flushed,
f16/f64 kept). Reports: denormal inputs flushed?, denormal results flushed?, error over normal values, special values.
Run: python -E -P halfprobe.py"""
import os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import igpu
from igpu import Gpu, assemble

OPS = ["v_rcp_f16", "v_rsq_f16", "v_sqrt_f16", "v_exp_f16", "v_log_f16", "v_sin_f16", "v_cos_f16", "v_fract_f16",
       "v_floor_f16", "v_cvt_f32_f16", "v_cvt_f16_f32_from_half_bits"]
BODY = r'''
 s_load_dwordx2 s[10:11], s[0:1], 0x0
 s_load_dwordx2 s[12:13], s[0:1], 0x8
 s_lshl_b32 s2, s2, 7
 v_add_nc_u32_e32 v1, s2, v0
 v_lshlrev_b32_e32 v1, 2, v1
 s_waitcnt lgkmcnt(0)
 global_load_dword v2, v1, s[12:13]
 v_mov_b32_e32 v3, 0
 s_waitcnt vmcnt(0)
 {op}
 global_store_dword v1, v3, s[10:11]
'''


def code_for(op):
    if op == "v_cvt_f16_f32_from_half_bits":  # control: f32 denormal (mode flushes) -> f16
        ins = "v_cvt_f16_f32_e32 v3, v2"
    else:
        ins = f"{op}_e32 v3, v2"
    old = igpu.TEMPLATE
    igpu.TEMPLATE = old.replace(" .amdhsa_user_sgpr_kernarg_segment_ptr 1\n", " .amdhsa_user_sgpr_kernarg_segment_ptr 1\n .amdhsa_system_sgpr_workgroup_id_x 1\n")
    try:
        return assemble(BODY.format(op=ins), kargs=16, den32=0, den64=3)
    finally:
        igpu.TEMPLATE = old


def truth(op, h):
    x = h.astype(np.float64)
    with np.errstate(all="ignore"):
        return {"v_rcp_f16": lambda: 1 / x, "v_rsq_f16": lambda: 1 / np.sqrt(x), "v_sqrt_f16": lambda: np.sqrt(x),
                "v_exp_f16": lambda: np.exp2(x), "v_log_f16": lambda: np.log2(x),
                "v_sin_f16": lambda: np.sin(2 * np.pi * (x - np.trunc(x))), "v_cos_f16": lambda: np.cos(2 * np.pi * (x - np.trunc(x))),
                "v_fract_f16": lambda: x - np.floor(x), "v_floor_f16": lambda: np.floor(x)}[op]()


def main():
    gpu = Gpu()
    hb = np.arange(65536, dtype=np.uint32)
    inp = gpu.alloc(hb.tobytes()); out = gpu.alloc(b"\0" * (4 * 65536))
    h = hb.astype(np.uint16).view(np.float16)
    ah = np.abs(h.astype(np.float64))
    TINY = 2.0 ** -14
    print(f"device {gpu.name}; FLOAT_MODE 0xC0 (f32 flush, f16 keep); all 65536 halves")
    for op in OPS:
        gpu.run(code_for(op), struct.pack("<QQ", out.value, inp.value), block=128, grid=512)
        y = np.frombuffer(gpu.read(out, 4 * 65536), dtype=np.uint32)
        np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"half-{op}.npy"), y)
        if op == "v_cvt_f32_f16":
            f = y.view(np.float32)
            din = (ah > 0) & (ah < TINY)
            print(f"== {op}: denormal half in -> f32 zero {int((f[din] == 0).sum())} of {din.sum()} (exact otherwise: "
                  f"{int((f[np.isfinite(h)] == h[np.isfinite(h)].astype(np.float32)).sum())} of {int(np.isfinite(h).sum())})")
            continue
        if op == "v_cvt_f16_f32_from_half_bits":
            # inputs read as f32 bits 0..65535 = f32 denormals (all): mode 0xC0 flushes f32 inputs
            r = (y & 0xffff).astype(np.uint16)
            print(f"== v_cvt_f16_f32 on f32 denormals (control of the f32 flush): results zero {int(((r & 0x7fff) == 0).sum())} of 65535")
            continue
        r = (y & 0xffff).astype(np.uint16).view(np.float16).astype(np.float64)
        hi = int((y >> 16).max())
        tr = truth(op, h)
        tr16 = tr.astype(np.float16)
        with np.errstate(all="ignore"):
            nin = (ah >= TINY) & np.isfinite(h)
            nout = np.isfinite(tr) & (np.abs(tr) >= TINY) & (np.abs(tr) <= 65504)
            m = nin & nout
            if op in ("v_sin_f16", "v_cos_f16"):
                err = np.abs(r[m] - tr[m]) / 2.0 ** -11
                what = "abs error in 2^-11"
            else:
                err = np.abs(r[m] - tr[m]) / np.spacing(np.abs(tr16[m])).astype(np.float64)
                what = "last places"
            exact = ((y[m] & 0xffff).astype(np.uint16) == tr16[m].view(np.uint16)).mean()
            din = (ah > 0) & (ah < TINY)
            dres = din & np.isfinite(tr)
            dout = nin & np.isfinite(tr) & (np.abs(tr) > 2.0 ** -25) & (np.abs(tr) < TINY)
            line = (f"== {op}: high half {hi:#x}; normal->normal {m.sum()}: correctly rounded {100 * exact:.2f} %, max {err.max():.3f} {what}; "
                    f"denormal in {din.sum()}: result as if input 0 {int((r[din] == truth(op, np.zeros(din.sum(), np.float16))).sum() if op not in ('v_rcp_f16','v_rsq_f16','v_log_f16') else (np.isinf(r[din])).sum())}, "
                    f"right to a place {int((np.abs(r[dres] - tr[dres]) <= np.spacing(np.abs(tr16[dres])).astype(np.float64)).sum())}")
            if dout.any():
                line += f"; denormal results ({dout.sum()}): zero {int((r[dout] == 0).sum())}, kept {int(((np.abs(r[dout]) > 0) & (np.abs(r[dout]) < TINY)).sum())}"
            print(line)
            if (err > 1).any():
                i = np.flatnonzero(m)[np.argmax(err)]
                print(f"     worst: x={h[i]!r} ({hb[i]:04x}) hw={r[i]!r} ({y[i] & 0xffff:04x}) truth={tr[i]!r}")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
