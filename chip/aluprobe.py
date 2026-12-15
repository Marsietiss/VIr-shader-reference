"""ALU sweep on gfx1036 in the title's mode (FLOAT_MODE 0xC0, DX10 clamp on, IEEE off): every op on 512 lanes of
special + random inputs, written as model cases (cases\\alu-<op>-<g>.case). Run: python -E -P aluprobe.py"""
import os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import igpu
from igpu import Gpu, assemble, write_case

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = os.path.join(HERE, "cases"); os.makedirs(CASES, exist_ok=True)

ONE = ["v_rcp_f32", "v_rcp_iflag_f32", "v_rsq_f32", "v_sqrt_f32", "v_exp_f32", "v_log_f32", "v_sin_f32", "v_cos_f32",
       "v_fract_f32", "v_floor_f32", "v_ceil_f32", "v_trunc_f32", "v_rndne_f32", "v_cvt_i32_f32", "v_cvt_u32_f32",
       "v_cvt_f32_i32", "v_cvt_f32_u32", "v_cvt_f16_f32", "v_cvt_f32_f16", "v_cvt_flr_i32_f32", "v_cvt_rpi_i32_f32",
       "v_frexp_mant_f32", "v_frexp_exp_i32_f32", "v_cvt_f32_ubyte0", "v_cvt_f32_ubyte3", "v_rcp_f16", "v_sqrt_f16",
       "v_rsq_f16", "v_exp_f16", "v_log_f16", "v_sin_f16", "v_cos_f16", "v_fract_f16", "v_floor_f16", "v_rndne_f16",
       "v_cvt_i16_f16", "v_cvt_u16_f16", "v_cvt_f16_i16", "v_cvt_f16_u16", "v_bfrev_b32", "v_ffbh_u32", "v_ffbl_b32",
       "v_ffbh_i32", "v_not_b32", "v_cvt_off_f32_i4", "v_frexp_mant_f16", "v_frexp_exp_i16_f16"]
TWO = ["v_add_f32", "v_sub_f32", "v_subrev_f32", "v_mul_f32", "v_mul_legacy_f32", "v_min_f32", "v_max_f32",
       "v_ldexp_f32", "v_cvt_pkrtz_f16_f32", "v_add_f16", "v_sub_f16", "v_mul_f16", "v_min_f16", "v_max_f16",
       "v_ldexp_f16", "v_mul_hi_u32", "v_mul_lo_u32", "v_mul_hi_i32", "v_mul_u32_u24", "v_mul_i32_i24",
       "v_mul_hi_u32_u24", "v_lshlrev_b32", "v_lshrrev_b32", "v_ashrrev_i32", "v_bfm_b32", "v_min_i32", "v_max_u32",
       "v_cvt_pknorm_i16_f32", "v_cvt_pknorm_u16_f32", "v_cvt_pk_u16_u32", "v_cvt_pk_i16_i32", "v_bcnt_u32_b32",
       "v_mbcnt_lo_u32_b32", "v_xnor_b32", "v_pack_b32_f16", "v_cvt_pk_u8_f32_two", "v_add_nc_u32", "v_sub_nc_u32"]
THREE = ["v_fma_f32", "v_mad_f32", "v_mac_f32", "v_fmac_f32", "v_med3_f32", "v_min3_f32", "v_max3_f32", "v_cubeid_f32",
         "v_cubesc_f32", "v_cubetc_f32", "v_cubema_f32", "v_bfe_u32", "v_bfe_i32", "v_bfi_b32", "v_alignbit_b32",
         "v_alignbyte_b32", "v_fma_f16", "v_mad_u32_u24", "v_mad_i32_i24", "v_sad_u8", "v_sad_u32", "v_lerp_u8",
         "v_med3_i32", "v_med3_u32", "v_min3_f16", "v_max3_f16", "v_med3_f16", "v_cvt_pk_u8_f32", "v_xad_u32",
         "v_lshl_add_u32", "v_add_lshl_u32", "v_and_or_b32", "v_or3_b32", "v_perm_b32", "v_msad_u8", "v_fma_mix_f32",
         "v_fma_mixlo_f16", "v_div_fixup_f32", "v_mad_u64_u32_lo"]

FLOATS = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 0.25, 3.0, 1.5, 0.1, -0.1, 255.0, 256.0, 65504.0, 65520.0, 1e10, -1e10,
          2147483520.0, 2147483648.0, -2147483648.0, -2147483904.0, 4294967296.0, 4294967040.0, 16777216.0, 16777217.0,
          3.4028235e38, -3.4028235e38, 1.1754944e-38, -1.1754944e-38, 6.1035156e-05, 5.9604645e-08, 0.999999940, 1.00000012,
          float("inf"), float("-inf"), 0.75, -0.75, 100.5, -100.5, 0.4999999701976776, 2.5, -2.5]
SPECIAL_BITS = [0x7fc00000, 0xffc00000, 0x7f800001, 0x00000001, 0x80000001, 0x007fffff, 0x00400000, 0x3c00, 0x7c00,
                0xfc00, 0x7e00, 0x0001, 0x8001, 0x03ff, 0x3c003c00, 0x7bff7bff, 0xffffffff, 0x80000000, 0x7fffffff,
                0x0000ffff, 0x00ff00ff, 0x12345678, 0xdeadbeef, 0x0000001f, 0x00000020, 0x00000021, 0x01020304]


def pool(n, seed):
    rng = np.random.default_rng(seed)
    base = [struct.unpack("<I", struct.pack("<f", f))[0] for f in FLOATS] + SPECIAL_BITS
    vals = list(base)
    while len(vals) < n:
        k = rng.integers(0, 4)
        if k == 0:
            vals.append(int(rng.integers(0, 1 << 32)))
        elif k == 1:
            vals.append(struct.unpack("<I", struct.pack("<f", float(rng.normal() * 10.0 ** int(rng.integers(-3, 4)))))[0])
        elif k == 2:
            h = np.float16(rng.normal() * 10.0 ** int(rng.integers(-2, 3))).view(np.uint16)
            vals.append(int(h) | int(rng.integers(0, 1 << 16)) << 16)
        else:
            vals.append(int(rng.integers(0, 64)))
    return np.array(vals[:n], dtype=np.uint32)


def instr(op):
    if op.endswith("_two"):
        return f"{op[:-4]} v4, v1, v2, 0"
    if op == "v_mad_u64_u32_lo":
        return "v_mad_u64_u32 v[4:5], s20, v1, v2, v[6:7]"
    if op in ("v_mac_f32", "v_fmac_f32"):
        return f"v_mov_b32_e32 v4, v3\n {op} v4, v1, v2"
    if op in ("v_fma_mix_f32", "v_fma_mixlo_f16"):
        return f"{op} v4, v1, v2, v3 op_sel_hi:[1,0,1]"
    if op in ONE:
        return f"{op} v4, v1"
    if op in TWO:
        return f"{op} v4, v1, v2"
    return f"{op} v4, v1, v2, v3"


BODY = r'''
 s_load_dwordx2 s[10:11], s[0:1], 0x0
 s_load_dwordx2 s[12:13], s[0:1], 0x8
 s_lshl_b32 s2, s2, 8
 v_add_nc_u32_e32 v8, s2, v0
 v_lshlrev_b32_e32 v9, 4, v8
 v_lshlrev_b32_e32 v10, 3, v8
 v_mov_b32_e32 v5, 0
 v_mov_b32_e32 v6, 0
 v_mov_b32_e32 v7, 0
 s_waitcnt lgkmcnt(0)
 global_load_dwordx4 v[0:3], v9, s[12:13]
 s_mov_b32 s20, 0
 s_waitcnt vmcnt(0)
 v_mov_b32_e32 v4, 0xdeadbeef
 {instr}
 global_store_dwordx2 v10, v[4:5], s[10:11]
'''


def code(op):
    old = igpu.TEMPLATE
    igpu.TEMPLATE = old.replace(" .amdhsa_user_sgpr_kernarg_segment_ptr 1\n", " .amdhsa_user_sgpr_kernarg_segment_ptr 1\n .amdhsa_system_sgpr_workgroup_id_x 1\n")
    try:
        return assemble(BODY.format(instr=instr(op)), kargs=16, clamp=1, den32=0, den64=3, ieee=0)
    finally:
        igpu.TEMPLATE = old


def main():
    gpu = Gpu()
    G, L = 2, 256
    n = G * L
    a, b, c = pool(n, 1), pool(n, 2)[::-1].copy(), pool(n, 3)
    rng = np.random.default_rng(4)
    b = np.concatenate([b[: n // 2], rng.permutation(a)[: n - n // 2]])  # half the lanes pair the pool with itself
    inp_b = np.stack([a, a, b, c], axis=1).astype(np.uint32).tobytes()  # v0 (overwritten by load) = a, v1 = a, v2 = b, v3 = c
    inp = gpu.alloc(inp_b); out = gpu.alloc(b"\0" * (8 * n))
    k = struct.pack("<QQ", out.value, inp.value)
    done, bad = 0, []
    for op in ONE + TWO + THREE:
        try:
            cd = code(op)
        except RuntimeError as e:
            bad.append((op, str(e).splitlines()[1] if "\n" in str(e) else str(e)[:120]))
            continue
        gpu.run(cd, k, block=L, grid=G)
        r = gpu.read(out, 8 * n)
        for g in range(G):
            write_case(os.path.join(CASES, f"alu-{op}-{g}.case"), f"alu {op} group {g}", cd, k, [[g]],
                       [(inp.value, inp_b), (out.value, b"\0" * (8 * n))], [(out.value + 8 * L * g, r[8 * L * g: 8 * L * (g + 1)])],
                       threads=(L, 1, 1), float_mode=0xC0, lane_bytes=8)
        done += 1
    print(f"{done} ops run on the chip, cases written; not assembled: {len(bad)}")
    for op, e in bad:
        print("   ", op, "-", e)


if __name__ == "__main__":
    main()
