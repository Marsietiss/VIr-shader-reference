"""ALU sweep 2 (MODEL-FIX-1): every vector op the decoder knows and gfx1036's assembler takes, 1024 lanes each, inputs
by type (all 8^3 combinations of special values, then close exponents, then anything), modifiers, round modes, DPP/SDWA.
One case file an op and variant in cases2. Output of a lane: v8..v10 and v11 = its VCC bit after the instruction.
Run: python -E -P alu3.py [name filter]   (gfx1036 only; every dispatch 1024 lanes, well under 1 ms)"""
import os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import igpu
from igpu import Gpu, assemble, write_case
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "cases2")
L, G = 256, 4; N = L * G
BODY = r'''
 s_load_dwordx2 s[10:11], s[0:1], 0x0
 s_load_dwordx2 s[12:13], s[0:1], 0x8
 s_lshl_b32 s2, s2, 8
 v_add_nc_u32_e32 v12, s2, v0
 v_lshlrev_b32_e32 v13, 5, v12
 v_lshlrev_b32_e32 v14, 4, v12
 s_waitcnt lgkmcnt(0)
 global_load_dwordx4 v[1:4], v13, s[12:13]
 global_load_dwordx3 v[5:7], v13, s[12:13] offset:16
 s_waitcnt vmcnt(0)
 v_mov_b32_e32 v8, 0xdeadbeef
 v_mov_b32_e32 v9, 0xcafef00d
 v_mov_b32_e32 v10, 0x12345678
 v_mov_b32_e32 v11, 0
 v_cmp_ne_u32_e32 vcc_lo, 0, v7
 {pre}
 {instr}
 {post}
 v_cndmask_b32_e64 v11, 0, 1, vcc_lo
 global_store_dwordx4 v14, v[8:11], s[10:11]
'''
def code(instr, pre="", post="", den32=0, den64=3, clamp=1, ieee=0):
    old = igpu.TEMPLATE
    igpu.TEMPLATE = old.replace(" .amdhsa_user_sgpr_kernarg_segment_ptr 1\n", " .amdhsa_user_sgpr_kernarg_segment_ptr 1\n .amdhsa_system_sgpr_workgroup_id_x 1\n")
    try:
        return assemble(BODY.format(instr=instr, pre=pre, post=post), kargs=16, clamp=clamp, den32=den32, den64=den64, ieee=ieee)
    finally:
        igpu.TEMPLATE = old

f32b = lambda x: struct.unpack("<I", struct.pack("<f", x))[0]
f64b = lambda x: struct.unpack("<Q", struct.pack("<d", x))[0]
SP32 = [0x7fc01234, 0xffc05678, 0x7f800ABC, 0xff800001, 0x7f800000, 0xff800000, 0x80000000, f32b(1.0)]
SP16 = [0x7e12, 0xfe56, 0x7c0a, 0xfc01, 0x7c00, 0xfc00, 0x8000, 0x3c00]
SP64 = [0x7ff8000012345678, 0xfff8000087654321, 0x7ff0000000000abc, 0xfff0000000000001, 0x7ff0 << 48, 0xfff0 << 48, 1 << 63, f64b(1.0)]
E32 = [0, 1, 0x007fffff, 0x80000001, 0x00800000, 0x80800000, 0x7f7fffff, 0xff7fffff, 0x3f7fffff, 0x3f800001, f32b(.5), f32b(-.5), f32b(1.5), f32b(2.5), f32b(-2.5),
       f32b(-1.5), f32b(2147483520.0), f32b(2147483648.0), f32b(-2147483648.0), f32b(-2147483904.0), f32b(4294967040.0), f32b(4294967296.0), f32b(65504.0), f32b(65519.9),
       f32b(65520.0), f32b(2**-14), f32b(2**-24), f32b(2**-25), f32b(1.5 * 2**-25), f32b(-2.0**-25), f32b(255.5), f32b(255.0), f32b(254.5), f32b(-0.4), f32b(0.49999997), f32b(8388607.5),
       f32b(32767.5), f32b(32768.0), f32b(-32768.5), f32b(65535.5), f32b(0.25), f32b(0.75), f32b(3.0), f32b(1 / 3), 0x00000100, 0x7e800000, 0x7f000000, 0x00400000, f32b(6.1e-5)]
E16 = [0, 1, 0x03ff, 0x8001, 0x0400, 0x8400, 0x7bff, 0xfbff, 0x3bff, 0x3c01, 0x3800, 0xb800, 0x3e00, 0x4100, 0xc100, 0x4248, 0x7800, 0x5bf8, 0x6400, 0x77ff, 0xf800, 0x0200, 0x3400, 0x3a00, 0x4200, 0x3555]
E64 = [0, 1, (1 << 52) - 1, 1 << 63 | 1, 1 << 52, 0x7fefffffffffffff, 0xffefffffffffffff, f64b(0.5), f64b(-0.5), f64b(1.5), f64b(2.5), f64b(-2.5), f64b(2147483647.5), f64b(-2147483648.5), f64b(-2147483649.0), f64b(4294967295.5),
       f64b(4294967296.0), f64b(1.0 + 2**-24), f64b(1.0 + 3 * 2**-24), f64b(3.4028235677973366e38), f64b(3.40282356e38), f64b(1e-40), f64b(1.1754943508222875e-38), f64b(1e39), f64b(2**-149), f64b(2**-150), f64b(4503599627370495.5), f64b(0.75), f64b(1 / 3), f64b(-0.9999999999999999), f64b(1 - 2**-53)]
EI = [0, 1, 2, 3, 31, 32, 33, 63, 64, 127, 128, 255, 256, 0x7fff, 0x8000, 0xffff, 0x10000, 0x7fffff, 0x800000, 0xffffff, 0x1000000, 0x7fffffff, 0x80000000, 0x80000001, 0xffffffff, 0xfffffffe, 0xffff8000, 0xffff7fff, 0x00ff00ff, 0xff00ff00, 0x01020304, 0x0c0d0e0f, 0x0b0a0908]

def column(ty, k, rng, near):
    """1024 64-bit words of type ty for operand k."""
    sp, ed, sh, w = {"f32": (SP32, E32, 23, 32), "f16": (SP16, E16, 10, 16), "f64": (SP64, E64, 52, 64), "i": (EI, EI, 0, 32), "i64": (EI, EI, 0, 64)}[ty]
    v = np.zeros(N, dtype=np.uint64)
    for i in range(512):
        v[i] = sp[(i // 8 ** k) % 8] if ty[0] == "f" else rng.choice(ed)
    for i in range(512, N):
        r = int(rng.integers(0, 1 << 63)) << 1 | int(rng.integers(0, 2))
        r &= (1 << w) - 1
        kind = i % 4
        if ty[0] == "f":
            bias = (1 << (w - 1 - sh - 1)) - 1
            if kind == 0:
                r = int(rng.choice(np.array(ed, dtype=np.uint64)))
            elif kind < 3:
                e = bias + int(near[i]) + int(rng.integers(-2, 3)) * (kind - 1)
                e = min(max(e, 0), 2 * bias)
                r = r & ((1 << sh) - 1) | e << sh | (r >> (w - 1) & 1) << (w - 1)
        elif kind == 0:
            r = int(rng.choice(np.array(ed, dtype=np.uint64)))
        elif kind == 1:
            r &= 0xff
        v[i] = r
    if ty == "f16":  # the upper half: another half
        u = rng.permutation(v) & np.uint64(0xffff)
        v = v & np.uint64(0xffff) | u << np.uint64(16)
    if ty in ("f32", "i", "f16"):
        v |= rng.integers(0, 1 << 32, N, dtype=np.uint64) << np.uint64(32)
    if ty == "i64":
        v[::3] |= np.uint64(0xffffffff00000000)
    return v

def inputs(tys, seed):
    rng = np.random.default_rng(seed)
    near = rng.integers(-12, 13, N)
    c = [column(t, k, rng, near) for k, t in enumerate(tys)]
    a = np.zeros((N, 8), dtype=np.uint32)
    for k, x in enumerate(c):
        a[:, 2 * k] = (x & np.uint64(0xffffffff)).astype(np.uint32); a[:, 2 * k + 1] = (x >> np.uint64(32)).astype(np.uint32)
    a[:, 6] = rng.integers(0, 2, N)
    return a

def tys(op):
    t = op.split("_")[-1]
    if op.startswith("v_cvt_f32_ubyte") : return ["i"] * 3
    if op in ("v_ldexp_f32", "v_ldexp_f16", "v_ldexp_f64", "v_trig_preop_f64") or "_class_" in op: return [t, "i", "i"]
    if op == "v_cvt_pk_u8_f32": return ["f32", "i", "i"]
    if op.startswith("v_fma_mix"): return ["f32", "f16", "f32"]
    if op.startswith("v_dot") and "f16" in op: return ["f16", "f16", "f32"]
    if t in ("f16", "f32", "f64"): return [t] * 3
    if op.endswith("b64") or op.endswith("i64") or op.endswith("u64"): return ["i", "i64", "i64"] if "rev" in op else ["i64"] * 3
    return ["i", "i", "i64"] if op.startswith("v_mad_") and "64" in op else ["i64" if "sad_pk" in op else "i", "i", "i64" if "sad_pk" in op else "i"]

def forms(op):
    """instruction texts to try, in order"""
    R = lambda k, wide: f"v[{2*k+1}:{2*k+2}]" if wide else f"v{2*k+1}"
    f64 = op.endswith("_f64")
    if op.startswith("v_cmp"):
        w = op.endswith("64"); b = R(1, w and "_class_" not in op)
        return [f"{op} {a}{R(0, w)}, {b}" for a in (["vcc_lo, "] if op.startswith("v_cmp_") else [""])]
    if op == "v_cndmask_b32": return [f"{op}_e32 v8, v1, v3, vcc_lo"]
    if "_co_ci_" in op: return [f"{op}_e32 v8, vcc_lo, v1, v3, vcc_lo"]
    if "_co_" in op: return [f"{op} v8, vcc_lo, v1, v3"]
    if op.startswith("v_div_scale"): w = f64; return [f"{op} {'v[8:9]' if w else 'v8'}, vcc_lo, {R(0,w)}, {R(1,w)}, {R(2,w)}"]
    if op in ("v_mad_u64_u32", "v_mad_i64_i32"): return [f"{op} v[8:9], vcc_lo, v1, v3, v[5:6]"]
    if op.startswith("v_fmaak"): return [f"{op} v8, v1, v3, " + ("0x3f9d70a4" if op.endswith("32") else "0x3c7b")]
    if op.startswith("v_fmamk"): return [f"{op} v8, v1, " + ("0x3f9d70a4" if op.endswith("32") else "0x3c7b") + ", v3"]
    if "sad_pk" in op: return [f"{op} v[8:9], v[1:2], v3, v[5:6]"]
    if op == "v_mqsad_u32_u8": return []
    d64 = f64 and not (op.startswith("v_cvt_") or op.startswith("v_frexp_exp")) or op.startswith("v_cvt_f64_") or op.endswith(("rev_b64", "rev_i64"))
    s = [R(0, f64), R(1, f64), R(2, f64)]
    if op.endswith(("rev_b64", "rev_i64")): s = ["v1", "v[3:4]", ""]
    if op in ("v_ldexp_f64", "v_trig_preop_f64"): s[1] = "v3"
    d = "v[8:9]" if d64 else "v8"
    return [f"{op} {d}, {s[0]}", f"{op} {d}, {s[0]}, {s[1]}", f"{op} {d}, {s[0]}, {s[1]}, {s[2]}"]

SKIP = ("interp", "lane", "movrel", "swap", "nop", "pipeflush", "clrexcp", "cmpx")
ACC = ("v_fmac_", "v_mac_", "v_dot2c", "v_dot4c", "v_pk_fmac")
def jobs():
    ops = [l.strip() for l in open(os.path.join(HERE, "vops.txt"))]
    for op in ops:
        if any(s in op for s in SKIP): continue
        yield op, op, forms(op), {}
    # modifiers: sources' signs, clamp, omod
    for op in ["v_add_f32", "v_mul_f32", "v_mul_legacy_f32", "v_max_f32", "v_add_f16", "v_mul_f16", "v_max_f16", "v_add_f64", "v_mul_f64", "v_max_f64", "v_ldexp_f32", "v_ldexp_f16"]:
        w = op.endswith("64"); d, a, b = ("v[8:9]", "v[1:2]", "v[3:4]") if w else ("v8", "v1", "v3")
        bm = b if "ldexp" in op else f"-|{b}|"
        yield op + ".neg", op, [f"{op}_e64 {d}, -{a}, {bm}"], {}
        yield op + ".clamp", op, [f"{op}_e64 {d}, {a}, {b} clamp"], {}
        for o in ("mul:2", "mul:4", "div:2"): yield f"{op}.{o.replace(':','')}", op, [f"{op}_e64 {d}, {a}, {b} {o}"], {}
        yield op + ".clampmul2", op, [f"{op}_e64 {d}, {a}, {b} clamp mul:2"], {}
    for op in ["v_rcp_f32", "v_floor_f32", "v_fract_f32", "v_cvt_f32_f16", "v_cvt_f16_f32", "v_cvt_f32_u32", "v_cvt_f32_i32", "v_rcp_f16", "v_fract_f16", "v_mov_b32", "v_trunc_f32", "v_rndne_f32", "v_ceil_f32", "v_sqrt_f32", "v_log_f32", "v_rndne_f16", "v_cvt_f32_f64", "v_cvt_f64_f32", "v_fract_f64", "v_cvt_i32_f32", "v_cvt_u32_f32", "v_cvt_flr_i32_f32", "v_cvt_rpi_i32_f32", "v_frexp_mant_f32", "v_frexp_exp_i32_f32", "v_cvt_i16_f16", "v_cvt_u16_f16", "v_cvt_f32_ubyte1"]:
        for m, t in (("clamp", " clamp"), ("mul2", " mul:2"), ("div2", " div:2")):
            yield f"{op}.{m}", op, [f.replace(op, op + "_e64", 1) + t for f in forms(op)[:1]], {}
        yield f"{op}.neg", op, [f.replace(op, op + "_e64", 1).replace(", v", ", -v", 1) for f in forms(op)[:1]], {}
    for op in ["v_fma_f32", "v_med3_f32", "v_min3_f32", "v_max3_f32", "v_fma_f16", "v_med3_f16", "v_cubesc_f32", "v_cubetc_f32", "v_cubema_f32", "v_cubeid_f32", "v_div_fixup_f32"]:
        for m, t in (("clamp", " clamp"), ("mul2", " mul:2"), ("div2", " div:2")): yield f"{op}.{m}", op, [f"{op} v8, v1, v3, v5{t}"], {}
        yield f"{op}.neg", op, [f"{op} v8, -v1, |v3|, -|v5|"], {}
    for op in ["v_add_nc_u32", "v_sub_nc_u32", "v_mad_u32_u24", "v_mad_i32_i24", "v_mul_u32_u24", "v_sad_u8", "v_add_nc_u16", "v_sub_nc_i16", "v_add_nc_i16", "v_mad_u16", "v_mad_i16", "v_add_nc_i32", "v_sub_nc_i32", "v_sad_u32", "v_add_co_u32", "v_mad_i32_i16", "v_mad_u32_u16", "v_lerp_u8"]:
        f = [x.replace("_e32", "_e64").replace(op + " ", op + "_e64 " if op in ("v_mul_u32_u24",) else op + " ") + " clamp" for x in forms(op)]
        yield op + ".clamp", op, f, {}
    # 16-bit halves by op_sel
    for op in ["v_fma_f16", "v_med3_f16", "v_mad_u16", "v_min3_i16", "v_div_fixup_f16"]:
        yield op + ".opsel", op, [f"{op} v8, v1, v3, v5 op_sel:[1,0,1,1]"], {}
    for op in ["v_add_nc_u16", "v_max_i16", "v_lshlrev_b16", "v_pack_b32_f16", "v_cvt_pknorm_i16_f16"]:
        yield op + ".opsel", op, [f"{op} v8, v1, v3 op_sel:[1,0,0]", f"{op} v8, v1, v3 op_sel:[1,0]"], {}
    for op in ["v_fma_mix_f32", "v_fma_mixlo_f16", "v_fma_mixhi_f16"]:
        yield op + ".a", op, [f"{op} v8, v1, v3, v5 op_sel_hi:[0,1,0]"], {}
        yield op + ".b", op, [f"{op} v8, -v3, |v3|, v1 op_sel:[1,0,0] op_sel_hi:[1,1,0]"], {}
        yield op + ".c", op, [f"{op} v8, v1, v3, -v5 op_sel:[0,1,0] op_sel_hi:[0,1,0] clamp"], {}
        yield op + ".k", op, [f"{op} v8, v3, v3, 1.0 op_sel:[1,0,0] op_sel_hi:[1,1,1]"], {}
        yield op + ".k2", op, [f"{op} v8, v3, 0.5, 0.15915494 op_sel:[1,0,0] op_sel_hi:[1,1,1]"], {}
        yield op + ".kh", op, [f"{op} v8, v3, 0.5, 1.0 op_sel:[1,1,1] op_sel_hi:[1,1,1]"], {}
    for op in ["v_pk_add_f16", "v_pk_mul_f16", "v_pk_max_f16"]:
        yield op + ".sel", op, [f"{op} v8, v1, v3 op_sel:[1,0] op_sel_hi:[0,0] neg_lo:[1,0] neg_hi:[0,1]"], {}
        yield op + ".clamp", op, [f"{op} v8, v1, v3 clamp"], {}
        yield op + ".k", op, [f"{op} v8, v1, 2.0"], {}
        yield op + ".kh", op, [f"{op} v8, v1, 2.0 op_sel_hi:[1,0]"], {}
    yield "v_pk_fma_f16.sel", "v_pk_fma_f16", ["v_pk_fma_f16 v8, v1, v3, v5 op_sel:[1,0,1] op_sel_hi:[0,1,0] neg_lo:[1,0,0] neg_hi:[0,1,0] clamp"], {}
    yield "v_pk_fma_f16.k", "v_pk_fma_f16", ["v_pk_fma_f16 v8, v1, v3, 1.0"], {}
    for op in ["v_pk_add_i16", "v_pk_add_u16", "v_pk_sub_i16", "v_pk_mad_i16", "v_pk_lshlrev_b16"]:
        yield op + ".sel", op, [f"{op} v8, v1, v3{x} op_sel:[1,0{y}] op_sel_hi:[0,1{y}]" for x, y in (("", ""), (", v5", ",0"))], {}
        yield op + ".clamp", op, [f"{op} v8, v1, v3{x} clamp" for x in ("", ", v5")], {}
        yield op + ".k", op, [f"{op} v8, v1, 3{x}" for x in ("", ", v5")], {}
    # constants as sources
    for op in ["v_add_f32", "v_add_f16", "v_mul_legacy_f32"]:
        for n, k in (("inv2pi", "0.15915494"), ("m4", "-4.0"), ("i3", "3"), ("im1", "-1")): yield f"{op}.{n}", op, [f"{op}_e64 v8, {k}, v3"], {}
    for op in ["v_add_f64", "v_mul_f64"]:
        for n, k in (("inv2pi", "0.15915494309189532"), ("m4", "-4.0"), ("i3", "3"), ("im1", "-1"), ("lit", "0x40091eb8")): yield f"{op}.{n}", op, [f"{op} v[8:9], {k}, v[3:4]", f"{op} v[8:9], v[3:4], {k}"], {}
    # round modes (s_round_mode: 1:0 single, 3:2 half and double) and denormal modes
    for op in ["v_add_f32", "v_mul_f32", "v_fma_f32", "v_add_f16", "v_mul_f16", "v_fma_f16", "v_add_f64", "v_mul_f64", "v_fma_f64", "v_cvt_f16_f32", "v_cvt_f32_f64", "v_cvt_f32_u32", "v_cvt_f32_i32", "v_cvt_f16_i16", "v_cvt_f16_u16", "v_rcp_f16", "v_sqrt_f16", "v_rsq_f16", "v_exp_f16", "v_log_f16", "v_sin_f16", "v_rcp_f32", "v_sqrt_f32", "v_fract_f32", "v_fract_f16", "v_fract_f64",
               "v_fma_mix_f32", "v_fma_mixlo_f16", "v_cvt_pkrtz_f16_f32", "v_cvt_pk_u8_f32", "v_rndne_f32", "v_floor_f32", "v_ldexp_f32", "v_ldexp_f16", "v_ldexp_f64", "v_cvt_pknorm_i16_f32", "v_cvt_pknorm_u16_f32", "v_cvt_i32_f32", "v_rcp_f64", "v_sqrt_f64", "v_mul_legacy_f32", "v_cvt_f32_ubyte0"]:
        for r in (1, 2, 3): yield f"{op}.round{r}", op, forms(op), {"pre": f"s_round_mode {r | r << 2}", "post": "s_round_mode 0"}
    for op in ["v_add_f32", "v_mul_f32", "v_fma_f32", "v_max_f32", "v_rcp_f32", "v_cvt_f32_f16", "v_cvt_f16_f32", "v_mul_legacy_f32", "v_cmp_eq_f32", "v_cmp_class_f32", "v_floor_f32", "v_ldexp_f32", "v_med3_f32", "v_cubesc_f32", "v_cubema_f32", "v_fract_f32", "v_mov_b32", "v_cvt_f32_f64", "v_frexp_mant_f32", "v_cvt_rpi_i32_f32", "v_cvt_flr_i32_f32", "v_fma_mix_f32", "v_min3_f32"]:
        for d in (1, 2, 3): yield f"{op}.den{d}", op, forms(op), {"den32": d}
    for op in ["v_add_f16", "v_mul_f16", "v_fma_f16", "v_max_f16", "v_rcp_f16", "v_cvt_f32_f16", "v_cvt_f16_f32", "v_cmp_eq_f16", "v_floor_f16", "v_ldexp_f16", "v_pack_b32_f16", "v_pk_max_f16", "v_med3_f16", "v_fma_mixlo_f16", "v_fma_mix_f32", "v_add_f64", "v_mul_f64", "v_cvt_f64_f32", "v_cvt_f32_f64", "v_max_f64", "v_cvt_f16_i16"]:
        for d in (0, 1, 2): yield f"{op}.hden{d}", op, forms(op), {"den64": d}
    for op in ["v_add_f32", "v_max_f32", "v_med3_f32", "v_fract_f32", "v_cvt_i32_f32"]:
        yield f"{op}.noclamp", op, [f.replace(op, op + ("" if "med3" in op else "_e64"), 1) + " clamp" for f in forms(op)], {"pre": "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 8, 1), 0", "post": "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 8, 1), 1"}
    # SDWA and DPP
    for n, t in (("b1", "dst_sel:BYTE_1 dst_unused:UNUSED_PRESERVE src0_sel:WORD_1 src1_sel:BYTE_2"), ("w1pad", "dst_sel:WORD_1 dst_unused:UNUSED_PAD src0_sel:BYTE_3 src1_sel:WORD_0"), ("b2sext", "dst_sel:BYTE_2 dst_unused:UNUSED_SEXT src0_sel:sext src1_sel:DWORD")):
        for op, s0 in (("v_add_nc_u32", "v1"), ("v_and_b32", "v1"), ("v_mul_f32", "v1"), ("v_add_f16", "v1"), ("v_max_i16", "v1")):
            if "sext" in t and "src0_sel:sext" in t: t2, a = t.replace("src0_sel:sext", "src0_sel:BYTE_0"), ("sext(v1)" if op[-3] in "iu" or "b32" in op else "-v1")
            else: t2, a = t, s0
            yield f"{op}.sdwa-{n}", op, [f"{op}_sdwa v8, {a}, v3 {t2}"], {}
    for n, t in (("half", "dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1 src1_sel:WORD_1"), ("w1p", "dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:WORD_1 src1_sel:WORD_0"), ("w0p", "dst_sel:WORD_0 dst_unused:UNUSED_PRESERVE src0_sel:WORD_0 src1_sel:WORD_1")):
        for op in ("v_add_f16", "v_max_i16", "v_lshlrev_b16"): yield f"{op}.sdwa-{n}", op, [f"{op}_sdwa v8, v1, v3 {t}"], {}
        yield f"v_cvt_f16_f32.sdwa-{n}", "v_cvt_f16_f32", [f"v_cvt_f16_f32_sdwa v8, v1 {t.replace('src0_sel:WORD_1','src0_sel:DWORD').replace('src0_sel:WORD_0','src0_sel:DWORD').split(' src1')[0]}"], {}
        yield f"v_cvt_f32_f16.sdwa-{n}", "v_cvt_f32_f16", [f"v_cvt_f32_f16_sdwa v8, v1 {t.split(' src1')[0]}"], {}
        yield f"v_mov_b32.sdwa-{n}", "v_mov_b32", [f"v_mov_b32_sdwa v8, v1 {t.split(' src1')[0]}"], {}
    some = "s_mov_b32 s20, exec_lo\n s_and_b32 exec_lo, exec_lo, 0x6db7bdf3"
    for n, t in (("quad", "quad_perm:[1,2,3,0] row_mask:0xf bank_mask:0xf"), ("shl", "row_shl:3 row_mask:0xf bank_mask:0xf"), ("shr", "row_shr:5 row_mask:0xf bank_mask:0xf bound_ctrl:1"), ("ror", "row_ror:7 row_mask:0x1 bank_mask:0x5"), ("mir", "row_mirror row_mask:0xf bank_mask:0xf"), ("hmir", "row_half_mirror row_mask:0xf bank_mask:0xf fi:1"), ("8", "dpp8:[7,0,2,2,5,1,3,6]"), ("8fi", "dpp8:[7,0,2,2,5,1,3,6] fi:1")):
        for op in ("v_add_nc_u32", "v_sub_f32"):
            yield f"{op}.dpp-{n}", op, [f"{op}_dpp v8, v1, v3 {t}"], {}
            yield f"{op}.dppx-{n}", op, [f"{op}_dpp v8, v1, v3 {t}"], {"pre": some, "post": "s_mov_b32 exec_lo, s20"}
    for op in ("v_permlane16_b32", "v_permlanex16_b32"):
        for n, o in (("", ""), (".fi", " op_sel:[1,0]"), (".bc", " op_sel:[0,1]"), (".both", " op_sel:[1,1]")):
            yield op + n, op, [f"{op} v8, v1, s21, s22{o}"], {"pre": "s_mov_b32 s21, 0x93af5217\n s_mov_b32 s22, 0x0c4e6db8"}
            yield op + n + ".x", op, [f"{op} v8, v1, s21, s22{o}"], {"pre": "s_mov_b32 s21, 0x93af5217\n s_mov_b32 s22, 0x0c4e6db8\n " + some, "post": "s_mov_b32 exec_lo, s20"}
    for op in ("v_readlane_b32", "v_readfirstlane_b32", "v_writelane_b32", "v_swap_b32"):
        t = {"v_readlane_b32": "v_readlane_b32 s21, v1, 37\n v_mov_b32_e32 v8, s21", "v_readfirstlane_b32": "v_readfirstlane_b32 s21, v1\n v_mov_b32_e32 v8, s21", "v_writelane_b32": "s_mov_b32 s21, 0x1234\n v_writelane_b32 v8, s21, 35", "v_swap_b32": "v_swap_b32 v8, v9"}[op]
        yield op, op, [t], {}
        yield op + ".x", op, [t], {"pre": some + "\n s_bitset0_b32 exec_lo, 0", "post": "s_mov_b32 exec_lo, s20"}

def main():
    want = sys.argv[1] if len(sys.argv) > 1 else ""
    gpu = Gpu(); print("device", gpu.name)
    assert "Radeon" in gpu.name
    buf = {}; out = gpu.alloc(b"\0" * (16 * N)); done, bad = 0, []
    for name, op, texts, kw in jobs():
        if want and want not in name: continue
        cd = err = None
        for t in texts:
            try: cd = code(t, **kw); break
            except RuntimeError as e: err = str(e)
        if cd is None: bad.append((name, (err or "no form").replace("\n", " ")[:150])); continue
        key = tuple(tys(op))
        if key not in buf:
            b = inputs(key, 7 + len(buf)).tobytes(); buf[key] = (gpu.alloc(b), b)
        inp, ib = buf[key]
        k = struct.pack("<QQ", out.value, inp.value)
        gpu.run(cd, k, block=L, grid=G)
        r = gpu.read(out, 16 * N)
        den = kw.get("den32", 0) | kw.get("den64", 3) << 2
        write_case(os.path.join(OUT, f"{name}.case"), f"{name}", cd, k, [[g] for g in range(G)], [(inp.value, ib), (out.value, b"\0" * (16 * N))],
                   [(out.value, r)], threads=(L, 1, 1), float_mode=den << 4, lane_bytes=16)
        done += 1
    print(done, "cases; not assembled:", len(bad))
    for b in bad: print("  ", *b)

if __name__ == "__main__":
    main()
