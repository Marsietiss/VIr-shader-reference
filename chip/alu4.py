"""alu4.py [filter]: cases with inputs of their own (exponent sweeps, special pairs) -> cases2."""
import sys, os, struct
import numpy as np
import alu3
from alu3 import Gpu, code, write_case, L, G, N, OUT
def div(w, sweep, same=None):
    rng = np.random.default_rng(99); M, P = (8, 23) if w == 32 else (11, 52)
    v = np.zeros((N, 3), dtype=np.uint64)
    for i in range(N):
        for k in range(3):
            e = (1 << (M-1)) - 1 + int(rng.integers(-5, 6)) if k == 0 else sweep[(i % 32, i // 32)[k-1]]
            v[i, k] = int(rng.integers(0, 2)) << (w-1) | e << P | int(rng.integers(1, 1 << P))
        if rng.integers(0, 8) == 0: v[i, 1] &= np.uint64((1 << w) - (1 << P))
        if rng.integers(0, 8) == 0: v[i, 2] &= np.uint64((1 << w) - (1 << P))
        if same is not None: v[i, 0] = v[i, same]
    a = np.zeros((N, 8), dtype=np.uint32)
    for k in range(3): a[:, 2*k] = v[:, k] & np.uint64(0xffffffff); a[:, 2*k+1] = v[:, k] >> np.uint64(32)
    a[:, 6] = rng.integers(0, 2, N)
    return a
S32 = [0, 1, 2, 3, 20, 21, 22, 23, 24, 25, 26, 30, 31, 32, 94, 95, 96, 97, 98, 120, 126, 127, 128, 129, 160, 222, 223, 224, 252, 253, 254, 255]
S64 = [0, 1, 2, 3, 50, 51, 52, 53, 54, 55, 56, 120, 128, 254, 255, 256, 766, 767, 768, 769, 770, 1021, 1022, 1023, 1024, 1025, 1500, 1792, 2044, 2045, 2046, 2047]
def jobs():
    for w, S in ((32, S32), (64, S64)):
        o = f"v_div_scale_f{w}"; d, r = ("v8", "v1 v3 v5".split()) if w == 32 else ("v[8:9]", "v[1:2] v[3:4] v[5:6]".split())
        for n, k in (("", None), ("b", 1), ("c", 2)):
            yield f"{o}.sweep{n}", f"{o} {d}, vcc_lo, {r[0 if k is None else k]}, {r[1]}, {r[2]}", div(w, S, k), {}
        third = div(w, S); rg = np.random.default_rng(8); low = rg.integers(0, 70 if w == 32 else 140, N); q = 1 if w == 64 else 0; P = 20 if w == 64 else 23
        third[:, q] = third[:, q] & np.uint32(0x80000000 | (1 << P) - 1) | (low.astype(np.uint32) << P); hi = rg.integers(252 if w == 32 else 2044, 256 if w == 32 else 2048, N).astype(np.uint32)
        third[:, 2 + q] = third[:, 2 + q] & np.uint32(0x80000000 | (1 << P) - 1) | hi << P
        yield f"v_div_scale_f{w}.third", f"{o} {d}, vcc_lo, {r[0]}, {r[1]}, {r[2]}", third, {}
        yield f"v_div_fmas_f{w}.sweep", f"v_div_fmas_f{w} {d}, {r[0]}, {r[1]}, {r[2]}", div(w, S), {}
        yield f"v_div_fixup_f{w}.sweep", f"v_div_fixup_f{w} {d}, {r[0]}, {r[1]}, {r[2]}", div(w, S), {}
        yield f"v_div_scale_f{w}.sweepden", f"{o} {d}, vcc_lo, {r[0]}, {r[1]}, {r[2]}", div(w, S), ({"den32": 3} if w == 32 else {"den64": 0})
    I = lambda *t: alu3.inputs(t, 5)
    for op, ty in (("v_mul_i32_i24", "i"), ("v_mul_hi_u32_u24", "i"), ("v_mul_hi_i32_i24", "i"), ("v_add_co_ci_u32", "i"), ("v_lshlrev_b32", "i"), ("v_max_u32", "i"), ("v_mul_lo_u16", "i"), ("v_max_i16", "i"), ("v_add3_u32", "i"), ("v_mul_lo_u32", "i"), ("v_mul_hi_u32", "i"), ("v_bfe_u32", "i"), ("v_xad_u32", "i"), ("v_lshl_add_u32", "i"), ("v_med3_i32", "i"), ("v_mov_b32", "i"), ("v_cvt_norm_i16_f16", "f16"), ("v_and_b32", "i"), ("v_cndmask_b32", "i"), ("v_frexp_exp_i16_f16", "f16"), ("v_cvt_pk_u8_f32", "f32"), ("v_cvt_pknorm_i16_f32", "f32"), ("v_pack_b32_f16", "f16"), ("v_cvt_f16_i16", "i"), ("v_cvt_f16_u16", "i"), ("v_cvt_off_f32_i4", "i"), ("v_bfm_b32", "i"), ("v_msad_u8", "i"), ("v_sad_u16", "i"), ("v_sad_hi_u8", "i"), ("v_mad_u64_u32", "i")):
        n = 3 if op in ("v_add3_u32", "v_bfe_u32", "v_xad_u32", "v_lshl_add_u32", "v_med3_i32", "v_msad_u8", "v_sad_u16", "v_sad_hi_u8", "v_cndmask_b32") else 1 if op.startswith(("v_mov", "v_cvt_norm", "v_frexp", "v_cvt_f16", "v_cvt_off")) else 2
        s = ", ".join(("v1", "v3", "vcc_lo" if op == "v_cndmask_b32" else "v5")[:n])
        t = f"{op} v8, {s}"
        if "_co_ci" in op: t = f"{op}_e64 v8, vcc_lo, v1, v3, vcc_lo"
        elif op == "v_mad_u64_u32": t = f"{op} v[8:9], vcc_lo, v1, v3, v[5:6]"
        elif n < 3 and op not in ("v_mul_lo_u16", "v_max_i16", "v_mul_lo_u32", "v_mul_hi_u32", "v_cvt_pknorm_i16_f32", "v_pack_b32_f16", "v_bfm_b32", "v_cvt_pk_u8_f32"): t = f"{op}_e64 v8, {s}"
        elif op == "v_cndmask_b32": t = f"{op}_e64 v8, {s}"
        tt = (ty,) * 3
        for m, x in (("clamp2", " clamp"), ("mul2b", " mul:2")):
            yield f"{op}.{m}", t + x, I(*tt), {}
    for n, t in (("dwpres", "dst_sel:DWORD dst_unused:UNUSED_PRESERVE"), ("dwsext", "dst_sel:DWORD dst_unused:UNUSED_SEXT")):
        for op in ("v_add_f16", "v_max_i16"): yield f"{op}.sdwa-{n}", f"{op}_sdwa v8, v1, v3 {t} src0_sel:WORD_1 src1_sel:WORD_0", I(*(("f16" if "f16" in op else "i"),) * 3), {}
    h = ("f16", "f16", "f32")
    yield "v_dot2_f32_f16.sel", "v_dot2_f32_f16 v8, v1, v3, v5 op_sel:[1,0,0] op_sel_hi:[0,0,0] neg_lo:[1,0,0] neg_hi:[0,1,0]", I(*h), {}
    yield "v_dot2_f32_f16.negc", "v_dot2_f32_f16 v8, v1, v3, v5 neg_lo:[0,0,1]", I(*h), {}
    yield "v_dot2_f32_f16.negch", "v_dot2_f32_f16 v8, v1, v3, v5 neg_hi:[0,0,1]", I(*h), {}
    yield "v_dot2_f32_f16.clamp", "v_dot2_f32_f16 v8, v1, v3, v5 clamp", I(*h), {}
    for op in ("v_dot2_i32_i16", "v_dot2_u32_u16", "v_dot4_i32_i8", "v_dot4_u32_u8", "v_dot8_i32_i4", "v_dot8_u32_u4"):
        yield op + ".clamp", f"{op} v8, v1, v3, v5 clamp", I("i", "i", "i"), {}
        yield op + ".sel", f"{op} v8, v1, v3, v5 op_sel:[1,0,0] op_sel_hi:[0,1,0]", I("i", "i", "i"), {}
    # results just under the least normal number: is "too small" seen before or after the rounding?
    def tiny(M, P):
        a = np.zeros((N, 8), dtype=np.uint32); rng = np.random.default_rng(3); bias = (1 << (M-1)) - 1
        for i in range(N):
            e = int(rng.integers(1, 2 * bias - 1)); f = max(1, min(2 * bias, bias + 1 - e + int(rng.integers(-1, 1)))) if i % 8 else bias
            j = int(rng.integers(0, 6)); t = (1 << P) - int(rng.integers(0, 6))
            x, y = e << P | j, (f << P) - (1 << P) + t if t == 1 << P else (f - 1 if f > 1 else 0) << P | t
            s = int(rng.integers(0, 2))
            a[i, 0] = x | s << (M + P); a[i, 2] = y | int(rng.integers(0, 2)) << (M + P); a[i, 4] = int(rng.integers(0, 2)) << (M + P)
            if M == 8 and i % 8 == 7:  # a double just under 2^-126 for the conversion
                d = (1023 - 127 << 52 | (1 << 52) - int(rng.integers(0, 1 << 31)) * [1, 0, 1][i // 8 % 3]) if i % 16 == 7 else (1023 - 126 << 52) - int(rng.integers(0, 1 << 30))
                a[i, 0] = d & 0xffffffff; a[i, 1] = d >> 32
        return a
    yield "v_mul_f32.tiny", "v_mul_f32_e32 v8, v1, v3", tiny(8, 23), {}
    yield "v_mul_legacy_f32.tiny", "v_mul_legacy_f32_e32 v8, v1, v3", tiny(8, 23), {}
    yield "v_fma_f32.tiny", "v_fma_f32 v8, v1, v3, v5", tiny(8, 23), {}
    yield "v_cvt_f32_f64.tiny", "v_cvt_f32_f64_e32 v8, v[1:2]", tiny(8, 23), {}
    yield "v_mul_f16.tiny", "v_mul_f16_e32 v8, v1, v3", tiny(5, 10), {"den64": 0}
    yield "v_fma_f16.tiny", "v_fma_f16 v8, v1, v3, v5", tiny(5, 10), {"den64": 0}
    def narrow():
        a = np.zeros((N, 8), dtype=np.uint32); rng = np.random.default_rng(4)
        for i in range(N): a[i, 0] = ((113 << 23) - int(rng.integers(0, 1 << 15)) + (0 if i % 2 else int(rng.integers(0, 64)))) | int(rng.integers(0, 2)) << 31
        return a
    yield "v_cvt_f16_f32.tiny", "v_cvt_f16_f32_e32 v8, v1", narrow(), {"den64": 0}
    yield "v_pk_fmac_f16.k", "v_pk_fmac_f16 v8, 2.0, v3", I("f16", "f16", "f16"), {}
    yield "v_fmac_f16.opsel3", "v_fmac_f16_e64 v8, v1, v3 op_sel:[0,0,1]", I("f16", "f16", "f16"), {}
    yield "v_mov_b32.den", "v_mov_b32_e64 v8, -v1", I("f32", "f32", "f32"), {}
    yield "v_cndmask_b32.neg", "v_cndmask_b32_e64 v8, -v1, |v3|, vcc_lo", I("f32", "f32", "f32"), {}
def main():
    want = sys.argv[1] if len(sys.argv) > 1 else ""
    gpu = Gpu(); print("device", gpu.name); assert "Radeon" in gpu.name
    out = gpu.alloc(b"\0" * (16 * N)); done, bad = 0, []
    for name, text, a, kw in jobs():
        if want and want not in name: continue
        try: cd = code(text, **kw)
        except RuntimeError as e: bad.append((name, str(e).replace("\n", " ")[:140])); continue
        ib = a.tobytes(); inp = gpu.alloc(ib); k = struct.pack("<QQ", out.value, inp.value)
        gpu.run(cd, k, block=L, grid=G); r = gpu.read(out, 16 * N)
        den = kw.get("den32", 0) | kw.get("den64", 3) << 2
        write_case(os.path.join(OUT, f"{name}.case"), name, cd, k, [[g] for g in range(G)], [(inp.value, ib), (out.value, b"\0" * (16 * N))], [(out.value, r)], threads=(L, 1, 1), float_mode=den << 4, lane_bytes=16)
        done += 1
    print(done, "cases; not assembled:", len(bad))
    for b in bad: print("  ", *b)
main()
