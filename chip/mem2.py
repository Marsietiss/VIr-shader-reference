"""Buffer and group-memory sweep (MODEL-FIX-1): every buffer format read and written, sub-dword accesses and their bounds,
atomics, the data share's operations. Cases in cases3. Run: python -E mem2.py [filter]"""
import os, struct, sys
import numpy as np, igpu
from igpu import Gpu, assemble, vsharp, write_case
from alu3 import inputs, f32b, SP32, E32, SP16, E16
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "cases3")
L, G = 128, 2; N = L * G; DN = 16384
BODY = r'''
 s_load_dwordx2 s[10:11], s[0:1], 0x0
 s_load_dwordx2 s[12:13], s[0:1], 0x8
 s_load_dwordx4 s[4:7], s[0:1], 0x10
 s_load_dword s8, s[0:1], 0x20
 s_lshl_b32 s3, s2, 7
 v_add_nc_u32_e32 v12, s3, v0
 v_lshlrev_b32_e32 v13, 5, v12
 v_lshlrev_b32_e32 v14, 4, v12
 v_lshlrev_b32_e32 v15, 4, v0
 s_waitcnt lgkmcnt(0)
 global_load_dwordx4 v[1:4], v13, s[12:13]
 global_load_dwordx3 v[5:7], v13, s[12:13] offset:16
 s_waitcnt vmcnt(0)
 v_mov_b32_e32 v8, 0xdeadbeef
 v_mov_b32_e32 v9, 0xcafef00d
 v_mov_b32_e32 v10, 0x12345678
 v_mov_b32_e32 v11, 0x9abcdef0
 {instr}
 s_waitcnt vmcnt(0)
 s_waitcnt_vscnt null, 0x0
 global_store_dwordx4 v14, v[8:11], s[10:11]
'''
def code(instr, lds=0):
    old = igpu.TEMPLATE
    t = old.replace(" .amdhsa_user_sgpr_kernarg_segment_ptr 1\n", " .amdhsa_user_sgpr_kernarg_segment_ptr 1\n .amdhsa_system_sgpr_workgroup_id_x 1\n" + (f" .amdhsa_group_segment_fixed_size {lds}\n" if lds else ""))
    igpu.TEMPLATE = t.replace(".group_segment_fixed_size: 0", f".group_segment_fixed_size: {lds}")
    try: return assemble(BODY.format(instr=instr), kargs=64, clamp=1, den32=0, den64=3)
    finally: igpu.TEMPLATE = old
gpu = Gpu(); assert "Radeon" in gpu.name
rng = np.random.default_rng(11)
HALVES = np.array(SP16 + E16, dtype=np.uint16); WORDS = np.array(SP32 + E32, dtype=np.uint32)
def data_for(kind):
    d = np.frombuffer(rng.bytes(DN), dtype=np.uint8).copy()
    if kind == "half": d[:DN // 2] = rng.choice(HALVES, DN // 4).view(np.uint8)
    if kind == "word": d[:DN // 2] = rng.choice(WORDS, DN // 8).view(np.uint8)
    if kind == "small":  # 11, 11 and 10 bit floats with edge exponents
        a = rng.choice(np.array([0, 1, 63, 64, 0x3c0, 0x7c0, 0x7c1, 0x7ff, 0x7bf, 0x400], dtype=np.uint32), (3, DN // 8))
        d[:DN // 2] = (a[0] | a[1] << 11 | (a[2] >> 1) << 22).astype(np.uint32).view(np.uint8)
    return d.tobytes()
OUTB = gpu.alloc(b"\0" * (16 * N)); bad = []; done = 0
want = sys.argv[1] if len(sys.argv) > 1 else ""
def case(name, instr, inp, data=None, stride=0, records=DN, oob=3, soff=0, fmt=22, sel=None, lds=0, base=0, w1=0, w3=0):
    global done
    if want not in name: return
    data = data or data_for("")
    try: cd = code(instr, lds)
    except RuntimeError as e: bad.append((name, instr, str(e).split("error:")[-1][:100].replace("\n", " "))); return
    d = gpu.alloc(data); i = gpu.alloc(inp.tobytes())
    v = vsharp(d.value + base, stride, records, oob, fmt)
    if sel is not None:
        w = list(struct.unpack("<4I", v)); w[3] = w[3] & ~0xfff | sel[0] | sel[1] << 3 | sel[2] << 6 | sel[3] << 9; v = struct.pack("<4I", *w)
    if w1 or w3: w = list(struct.unpack("<4I", v)); w[1] |= w1; w[3] |= w3; v = struct.pack("<4I", *w)
    k = struct.pack("<QQ", OUTB.value, i.value) + v + struct.pack("<I", soff) + b"\0" * 28
    gpu.run(cd, k, block=L, grid=G)
    r = gpu.read(OUTB, 16 * N); after = gpu.read(d, DN)
    outs = [(OUTB.value, r)] + ([(d.value, after)] if any(x in instr for x in ("store", "atomic")) else [])
    p = os.path.join(OUT, name + ".case")
    write_case(p, name, cd, k, [[g] for g in range(G)], [(i.value, inp.tobytes()), (OUTB.value, b"\0" * (16 * N)), (d.value, data)], outs, threads=(L, 1, 1), float_mode=0xC0, lane_bytes=16)
    if lds:
        with open(p, "a") as f: f.write(f"lds_bytes {lds}\n")
    gpu.free(d); gpu.free(i); done += 1
def lanes(**k):
    a = rng.integers(0, 1 << 32, (N, 8), dtype=np.uint64).astype(np.uint32)
    for c, x in k.items(): a[:, int(c[1:]) - 1] = x
    return a
ids = np.arange(N, dtype=np.uint32)
SIZE = {**{n: 1 for n in range(1, 7)}, **{n: 2 for n in range(7, 20)}, **{n: 4 for n in range(20, 62)}, **{n: 8 for n in range(62, 72)}, **{n: 12 for n in (72, 73, 74)}, **{n: 16 for n in (75, 76, 77)}}
def kind(f): return "half" if f in (13, 29, 71) else "word" if f in (22, 64, 74, 77) else "small" if 30 <= f <= 43 else ""
def main():
    for f in range(0, 78):
        s = SIZE.get(f, 4); d = data_for(kind(f))
        idx = np.where(ids % 16 == 15, 1000 + ids, ids)
        case(f"fmt{f:02d}.load", "buffer_load_format_xyzw v[8:11], v1, s[4:7], 0 idxen", lanes(v1=idx), d, stride=s, records=N, oob=0, fmt=f)
        case(f"fmt{f:02d}.load16", "buffer_load_format_d16_xyzw v[8:9], v1, s[4:7], 0 idxen", lanes(v1=idx), d, stride=s, records=N, oob=0, fmt=f)
        a = inputs(["f32", "f32", "f32"], 31)[:, :]; pick = np.concatenate([np.arange(128), np.arange(512, 640)])
        v = a[pick][:, [0, 2, 4, 0]].copy(); v[:, 3] = rng.permutation(v[:, 0])
        if f in (5, 6, 11, 12, 18, 19, 20, 21, 27, 28, 48, 49, 54, 55, 60, 61, 62, 63, 69, 70, 72, 73, 75, 76): v = rng.choice(np.array([0, 1, 2, 127, 128, 255, 256, 511, 512, 1023, 1024, 32767, 32768, 65535, 65536, 0x7fffffff, 0x80000000, 0xffffffff, 0xffffff80, 0xffff8000, 0xffff7fff, 0xfffffdff, 0xfffffe00, 3, 4], dtype=np.uint32), (N, 4))
        elif kind(f) == "" and f not in (13, 22): v[::2] = (rng.random((N // 2, 4)).astype(np.float32) * np.float32(2.2) - np.float32(1.1)).view(np.uint32) if f % 2 or True else 0
        if f in (3, 4, 9, 10, 16, 17, 25, 26, 52, 53, 58, 59, 67, 68): v[::2] = (rng.normal(size=(N // 2, 4)).astype(np.float32) * np.float32(300)).view(np.uint32)
        x = lanes(v1=idx); x[:, 1:5] = v
        case(f"fmt{f:02d}.store", "buffer_store_format_xyzw v[2:5], v1, s[4:7], 0 idxen", x, d, stride=s, records=N, oob=0, fmt=f)
        h = lanes(v1=idx)
        case(f"fmt{f:02d}.store16", "buffer_store_format_d16_xyzw v[2:3], v1, s[4:7], 0 idxen", h, d, stride=s, records=N, oob=0, fmt=f)
        if f in (1, 7, 13, 20, 22, 29, 36, 50, 56, 60, 64, 71, 74, 77):
            for n, c in (("x", "v8"), ("xy", "v[8:9]"), ("xyz", "v[8:10]")):
                case(f"fmt{f:02d}.load_{n}", f"buffer_load_format_{n} {c}, v1, s[4:7], 0 idxen", lanes(v1=idx), d, stride=s, records=N, oob=0, fmt=f)
                st = {"x": "v2", "xy": "v[2:3]", "xyz": "v[2:4]"}[n]
                case(f"fmt{f:02d}.store_{n}", f"buffer_store_format_{n} {st}, v1, s[4:7], 0 idxen", x, d, stride=s, records=N, oob=0, fmt=f)
            for q, sel in enumerate(((0, 1, 4, 5), (7, 6, 5, 4), (4, 4, 4, 1), (5, 0, 0, 1))):
                case(f"fmt{f:02d}.sel{q}", "buffer_load_format_xyzw v[8:11], v1, s[4:7], 0 idxen", lanes(v1=idx), d, stride=s, records=N, oob=0, fmt=f, sel=sel)
            case(f"fmt{f:02d}.raw", "buffer_load_format_xyzw v[8:11], v1, s[4:7], 0 offen", lanes(v1=600 - 32 + (ids % 32) * (s if s < 4 else 4)), d, stride=0, records=600, oob=3, fmt=f)
            case(f"fmt{f:02d}.part", "buffer_load_format_xyzw v[8:11], v[1:2], s[4:7], 0 idxen offen", lanes(v1=ids % 8, v2=(ids // 8) * min(s, 4)), d, stride=32, records=6, oob=0, fmt=f)
            case(f"fmt{f:02d}.storepart", "buffer_store_format_xyzw v[3:6], v[1:2], s[4:7], 0 idxen offen", lanes(v1=ids % 8 * 16 + ids // 128, v2=(ids // 8 % 16) * min(s, 4) * 0 + 32 - 16 + (ids // 8 % 8) * min(s, 4)) if False else lanes(v1=ids, v2=(ids % 8) * min(s, 4) + 32 - 5 * min(s, 4)), d, stride=32, records=N - 4, oob=0, fmt=f)
    for f in (20, 62, 72, 75, 60, 27, 48):  # what a store makes of the view's selects
        for q, sel in enumerate(((4, 5, 0, 1), (4, 0, 0, 1), (4, 5, 6, 1), (7, 6, 5, 4), (6, 5, 4, 7), (5, 4, 0, 1), (4, 4, 4, 4), (4, 5, 4, 5), (0, 0, 0, 4), (0, 1, 4, 5), (4, 5, 6, 7), (5, 5, 5, 5), (4, 0, 0, 5))):
            x = lanes(v1=ids); x[:, 1:5] = ids[:, None] * 4 % 250 + np.arange(4)[None, :] if f in (60,) else x[:, 1:5] & 1023 if f == 48 else x[:, 1:5]
            if f == 48: x[:, 1:5] = (ids[:, None] * 7 + np.arange(4)[None, :]) % 4 | rng.integers(0, 1, (N, 4), dtype=np.uint32)
            case(f"storesel{f:02d}.{''.join(map(str, sel))}", "buffer_store_format_xyzw v[2:5], v1, s[4:7], 0 idxen", x, data_for(""), stride=SIZE[f], records=N, oob=0, fmt=f, sel=sel)
            if f in (20, 62, 75): case(f"storesel{f:02d}.{''.join(map(str, sel))}.xy", "buffer_store_format_xy v[2:3], v1, s[4:7], 0 idxen", x, data_for(""), stride=SIZE[f], records=N, oob=0, fmt=f, sel=sel)
    # tbuffer: the instruction's own format over the view's
    for f in (1, 13, 22, 29, 36, 50, 56, 57, 64, 71, 74, 77):
        case(f"tbuf{f:02d}", f"tbuffer_load_format_xyzw v[8:11], v1, s[4:7], 0 format:{f} idxen offset:4", lanes(v1=ids), data_for(kind(f)), stride=24, records=N - 8, oob=0, fmt=22)
        case(f"tbuf{f:02d}.xy", f"tbuffer_load_format_xy v[8:9], v1, s[4:7], 0 format:{f} idxen", lanes(v1=ids), data_for(kind(f)), stride=24, records=N - 8, oob=0, fmt=60, sel=(4, 5, 0, 1))
    for f in (0, 1, 13, 22, 29, 36, 50, 56, 57, 62, 64, 71, 74, 77):
        for sel in ((4, 5, 6, 7), (7, 6, 5, 4), (4, 4, 4, 1), (4, 5, 0, 1)):
            q = "".join(map(str, sel)); x = lanes(v1=ids); x[:, 1:5] = rng.choice(WORDS, (N, 4)) if f not in (0, 50, 57, 62) else ids[:, None] % 50 + np.arange(4)[None, :] * 50
            case(f"tbufsel{f:02d}.{q}", f"tbuffer_load_format_xyzw v[8:11], v1, s[4:7], 0 format:{f} idxen offset:4", lanes(v1=ids), data_for(kind(f)), stride=24, records=N - 8, oob=0, fmt=22, sel=sel)
            case(f"tbufstore{f:02d}.{q}", f"tbuffer_store_format_xyzw v[2:5], v1, s[4:7], 0 format:{f} idxen offset:4", x, data_for(""), stride=24, records=N - 8, oob=0, fmt=22, sel=sel)
            if sel[0] == 4: case(f"tbufstore{f:02d}.{q}.xy", f"tbuffer_store_format_xy v[2:3], v1, s[4:7], 0 format:{f} idxen", x, data_for(""), stride=24, records=N - 8, oob=0, fmt=56, sel=sel)
        case(f"tbuf{f:02d}.d16", f"tbuffer_load_format_d16_xyzw v[8:9], v1, s[4:7], 0 format:{f} idxen", lanes(v1=ids), data_for(kind(f)), stride=24, records=N - 8, oob=0, fmt=22)
    for f, n in ((22, 4), (75, 16), (56, 4)):  # every view with its third select's turn at the second place
        for sel in ((4, 7, 6, 5), (6, 7, 4, 5), (5, 7, 4, 6), (7, 7, 7, 7), (4, 7, 0, 1), (0, 7, 4, 5)):
            x = lanes(v1=ids); x[:, 1:5] = ids[:, None] * 4 % 250 + np.arange(4)[None, :] if f == 56 else x[:, 1:5]
            if f == 56: x[:, 1:5] = (x[:, 1:5].astype(np.float32) / np.float32(255)).view(np.uint32)
            case(f"storesel{f:02d}.{''.join(map(str, sel))}", "buffer_store_format_xyzw v[2:5], v1, s[4:7], 0 idxen", x, data_for(""), stride=n, records=N, oob=0, fmt=f, sel=sel)
    # swizzled views and those that add the lane's number: each index stride, element by element
    for st in range(4):
        for tid in (0, 1):
            for mode, reg, v in (("idxen offen", "v[1:2]", 1), ("offen", "v1", 0), ("idxen", "v1", 2), ("", "off", 3)):
                for oob in (0, 1, 3):
                    a = lanes(); a[:, 0] = ids // 3; a[:, 1] = ids * 4 % 24
                    if v == 0: a[:, 0] = ids * 4 % 48
                    for op, r in (("load_dword", "v8"), ("load_dwordx3", "v[8:10]"), ("store_dwordx2", "v[3:4]")):
                        pre = post = ""
                        if "store" in op:  # places of their own, so that no two waves meet
                            a = a.copy(); a[:, 0] = ids * 2 if v else ids // 32 * 8; a[:, 1] = 0 if v == 1 and 0 else ids % 2 * 8
                            if v == 1: a[:, 0] = ids // 2 * 2
                            if v == 0 and not tid: a[:, 0] = ids * 8
                            if v == 3: pre = f"v_cmp_gt_u32_e32 vcc_lo, {32 if tid else 1}, v12\n s_and_saveexec_b32 s20, vcc_lo\n "; post = "\n s_mov_b32 exec_lo, s20"
                        case(f"swiz{st}{tid}{v}{oob}.{op}", pre + f"buffer_{op} {r}, {reg}, s[4:7], s8 {mode} offset:8" + post, a, stride=32, records=300 if "store" in op else 70, oob=oob, soff=0, w1=1 << 31, w3=st << 21 | tid << 23)
                if tid: case(f"tid{st}{v}.load", f"buffer_load_dwordx2 v[8:9], {reg}, s[4:7], s8 {mode} offset:8", a, stride=32, records=70, oob=0, soff=16, w3=st << 21 | 1 << 23)
    # elements under a dword, at every place, and at the ends of raw and structured views
    for op in ("ubyte", "sbyte", "ushort", "sshort", "ubyte_d16", "ubyte_d16_hi", "sbyte_d16", "sbyte_d16_hi", "short_d16", "short_d16_hi", "dword", "dwordx2", "dwordx3", "dwordx4"):
        r = {"dwordx2": "v[8:9]", "dwordx3": "v[8:10]", "dwordx4": "v[8:11]"}.get(op, "v8"); r2 = r.replace("v[8:", "v[3:").replace(":9]", ":4]").replace(":10]", ":5]").replace(":11]", ":6]") if "[" in r else "v3"
        case(f"load_{op}.raw", f"buffer_load_{op} {r}, v1, s[4:7], 0 offen", lanes(v1=np.where(ids < 128, ids, 1000 - 40 + ids - 128)), records=1000)
        case(f"load_{op}.rawoff", f"buffer_load_{op} {r}, v1, s[4:7], s8 offen offset:5", lanes(v1=960 + ids % 48), records=1000, soff=8)
        case(f"load_{op}.struct", f"buffer_load_{op} {r}, v[1:2], s[4:7], s8 idxen offen offset:2", lanes(v1=ids % 8, v2=ids // 8), stride=24, records=6, oob=0, soff=4)
        case(f"load_{op}.index", f"buffer_load_{op} {r}, v[1:2], s[4:7], 0 idxen offen", lanes(v1=ids % 8, v2=ids // 8), stride=24, records=6, oob=1)
        case(f"load_{op}.zero", f"buffer_load_{op} {r}, v1, s[4:7], 0 offen", lanes(v1=ids), records=3, oob=2)
        if "sbyte" in op or "sshort" in op or op in ("ubyte_d16", "short_d16"): continue
        st = {"ubyte": "byte", "ushort": "short", "ubyte_d16_hi": "byte_d16_hi"}.get(op, op)
        w = {"dword": 4, "dwordx2": 8, "dwordx3": 12, "dwordx4": 16}.get(op, 2)
        case(f"store_{st}.raw", f"buffer_store_{st} {r2}, v1, s[4:7], 0 offen", lanes(v1=ids * 17), records=N * 17 - 20)
        case(f"store_{st}.struct", f"buffer_store_{st} {r2}, v[1:2], s[4:7], 0 idxen offen", lanes(v1=ids, v2=ids % 8 + 24 - w - 3), stride=44, records=N - 5, oob=0)
        case(f"store_{st}.struct24", f"buffer_store_{st} {r2}, v[1:2], s[4:7], 0 idxen offen", lanes(v1=ids * 2, v2=ids % 8 + 24 - w - 3), stride=24, records=2 * N - 5, oob=0)
    # atomics, a place to each lane (and one shared)
    ops = ["add", "sub", "smin", "umin", "smax", "umax", "and", "or", "xor", "inc", "dec", "swap", "cmpswap", "csub", "fmin", "fmax", "fcmpswap"]
    for op in ops:
        for x2 in ("", "_x2"):
            w = 2 if x2 else 1; n = w * (2 if "cmpswap" in op else 1); r = "v3" if n == 1 else f"v[3:{2+n}]"
            d = np.frombuffer(data_for("word"), dtype=np.uint32).copy(); a = lanes(v1=ids * 24 + (ids % 4 == 3) * 4 * 0)
            a[:, 2] = np.where(ids % 3 == 0, d[ids * 6], rng.choice(WORDS, N)); a[:, 2 + w] = np.where(ids % 2 == 0, d[ids * 6], a[:, 2 + w])
            if "cmpswap" in op:
                a[:, 2 + w] = np.where(ids % 2 == 0, d[ids * 6], rng.choice(WORDS, N))
                if w == 2: a[:, 5] = np.where(ids % 4 < 3, d[ids * 6 + 1], a[:, 5])
            tail = f"\n v_mov_b32_e32 v8, v3\n v_mov_b32_e32 v9, v4\n v_mov_b32_e32 v10, v5\n v_mov_b32_e32 v11, v6"
            case(f"atomic_{op}{x2}", f"buffer_atomic_{op}{x2} {r}, v1, s[4:7], 0 offen glc\n s_waitcnt vmcnt(0){tail}", a, d.tobytes(), records=N * 24 - 30)
            case(f"atomic_{op}{x2}.noret", f"buffer_atomic_{op}{x2} {r}, v[1:2], s[4:7], 0 idxen offen\n{tail}", np.concatenate([ids[:, None], (ids[:, None] % 8) * 4 if w == 1 else (ids[:, None] % 4) * 8, a[:, 2:]], 1).astype(np.uint32), d.tobytes(), stride=24, records=N - 3, oob=0)
    for op in ("fmin", "fmax", "fcmpswap"):  # doubles with every special value
        n = 4 if op == "fcmpswap" else 2; D = np.array([0x7ff8000012345678, 0xfff8000087654321, 0x7ff0000000000abc, 0xfff0000000000001, 0x7ff0 << 48, 0xfff0 << 48, 1 << 63, 0, 1, 1 << 63 | 5, 0x3ff0 << 48, 0xbff0 << 48, 0x000fffffffffffff, 0x0010 << 48, 0x4000 << 48, 0x3ff0000000000001], dtype=np.uint64)
        o = D[ids % 16]; q = D[ids // 16]; d = np.zeros(DN // 8, dtype=np.uint64); d[:N] = o; a = lanes(v1=ids * 8)
        c = q if op == "fcmpswap" else q; x = rng.integers(0, 1 << 62, N, dtype=np.uint64) if op == "fcmpswap" else q
        a[:, 2] = x & np.uint64(0xffffffff); a[:, 3] = x >> np.uint64(32); a[:, 4] = c & np.uint64(0xffffffff); a[:, 5] = c >> np.uint64(32)
        case(f"atomic_{op}_x2.special", f"buffer_atomic_{op}_x2 v[3:{2+n}], v1, s[4:7], 0 offen glc\n s_waitcnt vmcnt(0)\n v_mov_b32_e32 v8, v3\n v_mov_b32_e32 v9, v4\n", a, d.tobytes())
        W = np.array([0x7fc01234, 0xffc05678, 0x7f800abc, 0xff800001, 0x7f800000, 0xff800000, 1 << 31, 0, 1, 1 << 31 | 5, 0x3f800000, 0xbf800000, 0x7fffff, 0x800000, 0x40000000, 0x3f800001], dtype=np.uint32)
        d = np.zeros(DN // 4, dtype=np.uint32); d[:N] = W[ids % 16]; a = lanes(v1=ids * 4); a[:, 2] = W[ids // 16]
        if op == "fcmpswap": a[:, 3] = a[:, 2]; a[:, 2] = rng.integers(0, 1 << 30, N)
        case(f"atomic_{op}.special", f"buffer_atomic_{op} {'v[3:4]' if op == 'fcmpswap' else 'v3'}, v1, s[4:7], 0 offen glc\n s_waitcnt vmcnt(0)\n v_mov_b32_e32 v8, v3\n", a, d.tobytes())
        for t, vals, w in (("32", W, 1), ("64", D, 2)):
            if op == "fcmpswap": continue
            g = op[1:]; a = lanes(); y = vals.astype(np.uint64)
            for k, z in ((0, y[ids % 16]), (2, y[ids // 16])): a[:, k] = z & np.uint64(0xffffffff); a[:, k + 1] = z >> np.uint64(32)
            r = "v[1:2]" if w == 2 else "v1"; r2 = "v[3:4]" if w == 2 else "v3"; p = "v[8:9]" if w == 2 else "v8"
            case(f"ds_{g}_f{t}.special", f"v_lshlrev_b32_e32 v15, 3, v0\n ds_write_b{t} v15, {r}\n s_barrier\n ds_{g}_f{t} v15, {r2}\n s_barrier\n ds_read_b{t} {p}, v15\n s_waitcnt lgkmcnt(0)", a, lds=1024)
            if w == 1 and op == "fmin": case("ds_add_f32.special", f"v_lshlrev_b32_e32 v15, 3, v0\n ds_write_b32 v15, v1\n s_barrier\n ds_add_f32 v15, v3\n s_barrier\n ds_read_b32 v8, v15\n s_waitcnt lgkmcnt(0)", a, lds=1024)
    # the data share: 16 bytes a lane, set, changed and read back
    init = "v_lshlrev_b32_e32 v15, 5, v0\n ds_write_b64 v15, v[4:5]\n ds_write_b64 v15, v[6:7] offset:8\n ds_write_b64 v15, v[1:2] offset:16\n ds_write_b64 v15, v[3:4] offset:24\n s_barrier\n"
    back = "\n s_waitcnt lgkmcnt(0)\n v_mov_b32_e32 v10, v8\n v_mov_b32_e32 v11, v9\n ds_read_b64 v[8:9], v15 offset:8\n s_waitcnt lgkmcnt(0)"
    for op in [l.split('"')[1] for l in open(os.path.join(HERE, "../../wt/igpu-oracle/crates/larp-shader/src/gfx10/opcodes.rs")) if '"ds_' in l]:
        if any(x in op for x in ("gws", "src2", "append", "consume", "ordered", "nop", "addtid", "permute", "swizzle", "condx", "wrap_rtn")): continue
        rtn = "rtn" in op or "read" in op; b64 = op.endswith("64") or op.endswith("_x2"); n = 4 if "b128" in op else 3 if "b96" in op else 2 if b64 else 1
        two = "read2" in op or "write2" in op or "xchg2" in op; reg = lambda a, n: f"v{a}" if n == 1 else f"v[{a}:{a+n-1}]"
        dst = reg(8, n * (2 if two else 1)) + ", " if rtn else ""
        src = "" if "read" in op else ", " + reg(1, n) + (", " + reg(3, n) if two or "cmpst" in op or "mskor" in op else "")
        off = " offset0:2 offset1:3" if two and not b64 else " offset0:1 offset1:2" if two else " offset:8"
        if "st64" in op: off = " offset0:0 offset1:1"
        spread = rng.choice(WORDS, (N, 8)); e = lanes(); e[::2] = spread[::2]; e[::4, 0] = e[::4, 5]; e[1::4, 2] = e[1::4, 5]
        # (64 elements apart: places of their own, so that no lane meets another's)
        far = init if "st64" not in op else init.replace("v_lshlrev_b32_e32 v15, 5, v0\n", "v_and_b32_e32 v15, 7, v0\n v_lshlrev_b32_e32 v15, 5, v15\n v_lshrrev_b32_e32 v16, 3, v0\n v_lshlrev_b32_e32 v16, 10, v16\n v_add_nc_u32_e32 v15, v15, v16\n ds_write_b64 v15, v[1:2] offset:256\n ds_write_b64 v15, v[4:5] offset:512\n s_barrier\n")
        case(op, far + f" {op} {dst}v15{src}{off}" + back, e, lds=16384 if "st64" in op else 4608)
        if op in ("ds_read_b32", "ds_write_b32", "ds_add_rtn_u32", "ds_read_u16", "ds_write_b16", "ds_read_u8"):
            case(op + ".edge", init + f" v_add_nc_u32_e32 v15, 0x800, v15\n {op} {dst}v15{src}" + back.replace("v15 offset:8", "v15"), e, lds=4096)
    for k, o in enumerate(("QUAD_PERM,1,2,3,0", "QUAD_PERM,0,0,2,2", "BITMASK_PERM,\"01pip\"", "BITMASK_PERM,\"pp0~1\"", "BROADCAST,8,3", "REVERSE,16", "SWAP,4")):
        for x in ("", ".x"):
            p = "s_mov_b32 s20, exec_lo\n s_and_b32 exec_lo, exec_lo, 0x6db7bdf3\n" if x else ""
            case(f"swizzle{k}{x}", p + f" ds_swizzle_b32 v8, v1 offset:swizzle({o})\n s_waitcnt lgkmcnt(0)" + ("\n s_mov_b32 exec_lo, s20" if x else ""), lanes(), lds=64)
    for r in (1, 5, 33, 40): # rotate: direction and count
        case(f"swizzle.rot{r}", f"ds_swizzle_b32 v8, v1 offset:{0xc000 | (r >> 5) << 10 | (r & 31) << 5 | (3 if r == 40 else 0)}\n s_waitcnt lgkmcnt(0)", lanes(), lds=64)
    for f in (0, 1, 3, 7): case(f"swizzle.fft{f}", f"ds_swizzle_b32 v8, v1 offset:{0xe000 | f}\n s_waitcnt lgkmcnt(0)", lanes(), lds=64)
    for x in ("", ".x"):
        p = "s_mov_b32 s20, exec_lo\n s_and_b32 exec_lo, exec_lo, 0x6db7bdf3\n" if x else ""
        case("ds_bpermute_b32" + x, p + "v_lshlrev_b32_e32 v3, 2, v3\n ds_bpermute_b32 v8, v3, v1 offset:4\n s_waitcnt lgkmcnt(0)" + ("\n s_mov_b32 exec_lo, s20" if x else ""), lanes(v3=rng.integers(0, 64, N)), lds=64)
        case("ds_permute_b32" + x, p + "v_lshlrev_b32_e32 v3, 2, v3\n ds_permute_b32 v8, v3, v1\n s_waitcnt lgkmcnt(0)" + ("\n s_mov_b32 exec_lo, s20" if x else ""), lanes(v3=(ids * 5 + 3) % 32), lds=64)
    # global memory under a dword
    for op in ("ubyte", "sbyte", "ushort", "sshort", "ubyte_d16", "ubyte_d16_hi", "sbyte_d16", "short_d16", "short_d16_hi", "dword", "dwordx3"):
        case(f"global_{op}", f"global_load_{op} {'v[8:10]' if op=='dwordx3' else 'v8'}, v1, s[4:5] offset:3", lanes(v1=ids * 7), records=0)
    print(done, "cases; not assembled", len(bad))
    for b in bad: print("  ", *b)
main()
