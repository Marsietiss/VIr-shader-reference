"""Buffer bounds and alignment on real RDNA2 (gfx1036): answers the reference model's 'open' buffer questions.

Data buffer bytes: byte i = i & 0xff (so an odd address is visible in the value). Each of 32 lanes gets its own
(index, offset); the result registers start at 0xdeadbeef so 'not written' and 'out of bounds = 0' differ.
Prints one line per case: lane inputs -> dwords read.
"""
import os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from igpu import Gpu, assemble, vsharp, write_case
CASES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cases')
os.makedirs(CASES, exist_ok=True)
N = [0]

BODY = r'''
 s_load_dwordx2 s[10:11], s[0:1], 0x0
 s_load_dwordx2 s[12:13], s[0:1], 0x8
 s_load_dwordx4 s[4:7], s[0:1], 0x10
 s_load_dword s8, s[0:1], 0x20
 v_lshlrev_b32_e32 v9, 3, v0
 v_lshlrev_b32_e32 v10, 4, v0
 s_waitcnt lgkmcnt(0)
 global_load_dwordx2 v[2:3], v9, s[12:13]
 v_mov_b32_e32 v4, 0xdeadbeef
 v_mov_b32_e32 v5, 0xdeadbeef
 v_mov_b32_e32 v6, 0xdeadbeef
 v_mov_b32_e32 v7, 0xdeadbeef
 s_waitcnt vmcnt(0)
 {instr}
 s_waitcnt vmcnt(0)
 global_store_dwordx4 v10, v[4:7], s[10:11]
'''

PAT = bytes(i & 0xff for i in range(8192))
gpu = Gpu()
data = gpu.alloc(PAT)
BASE = data.value + 1024  # room on both sides


def probe(instr, lanes, stride=0, records=0, oob=3, soffset=0, fmt=22, base_add=0):
    lanes = (lanes + [(0, 0)] * 32)[:32]
    code = assemble(BODY.format(instr=instr))
    inp = gpu.alloc(b"".join(struct.pack("<II", i & 0xffffffff, o & 0xffffffff) for i, o in lanes))
    out = gpu.alloc(b"\0" * 512)
    k = struct.pack("<QQ", out.value, inp.value) + vsharp(BASE + base_add, stride, records, oob, fmt) + struct.pack("<I", soffset) + b"\0" * 28
    start_in = gpu.read(inp, 256)
    gpu.run(code, k)
    r = gpu.read(out, 512)
    N[0] += 1
    write_case(os.path.join(CASES, f"buf-{N[0]:02d}.case"), f"buf {N[0]:02d} {instr} stride={stride} records={records} oob={oob} soffset={soffset} fmt={fmt} base+{base_add}",
               code, k, [[0]], [(data.value, PAT), (inp.value, start_in), (out.value, b"\0" * 512)], [(out.value, r)], float_mode=0xF0, lane_bytes=16)
    gpu.free(inp); gpu.free(out)
    return [struct.unpack_from("<4I", r, 16 * l) for l in range(32)]


def show(title, instr, lanes, n=1, **kw):
    res = probe(instr, lanes, **kw)
    print(f"## {title}: {instr} {kw}")
    for (i, o), r in zip(lanes, res):
        print(f"   idx={i:<5} off={o:<6} -> " + " ".join(f"{x:08x}" for x in r[:n]))
    sys.stdout.flush()


if __name__ == "__main__":
    print("device:", gpu.name, "base", hex(BASE))
    # 1. unaligned dword address, raw view (the U_Lim of 41aa4d3d)
    L = [(0, o) for o in (0, 1, 2, 3, 4, 5, 6, 7)]
    show("raw dword, odd offsets (offen)", "buffer_load_dword v4, v3, s[4:7], 0 offen", [(0, o) for o in range(8)], records=256, oob=3)
    show("raw dword, odd soffset", "buffer_load_dword v4, v3, s[4:7], s8 offen", [(0, o) for o in range(4)], records=256, oob=3, soffset=1)
    show("raw dword, odd base", "buffer_load_dword v4, v3, s[4:7], 0 offen", [(0, o) for o in range(4)], records=256, oob=3, base_add=2)
    show("raw dwordx2, odd offsets", "buffer_load_dwordx2 v[4:5], v3, s[4:7], 0 offen", [(0, o) for o in range(4)], n=2, records=256, oob=3)
    # 2. raw (oob 3) bounds: dword partly past the end, x4 partly past, scalar offset counted?
    show("raw bounds at end", "buffer_load_dword v4, v3, s[4:7], 0 offen", [(0, o) for o in (248, 249, 250, 251, 252, 253, 254, 255, 256)], records=256, oob=3)
    show("raw x4 straddling end", "buffer_load_dwordx4 v[4:7], v3, s[4:7], 0 offen", [(0, o) for o in (240, 244, 248, 252, 256)], n=4, records=256, oob=3)
    show("raw bounds, soffset 16", "buffer_load_dword v4, v3, s[4:7], s8 offen", [(0, o) for o in (224, 232, 236, 240, 244, 248, 252)], records=256, oob=3, soffset=16)
    show("raw bounds, inst offset 16", "buffer_load_dword v4, v3, s[4:7], 0 offen offset:16", [(0, o) for o in (224, 232, 236, 240, 244, 248)], records=256, oob=3)
    # 3. raw view read by index (model: open)
    show("raw view + idxen, stride 16", "buffer_load_dword v4, v[2:3], s[4:7], 0 idxen offen", [(i, 0) for i in (0, 1, 15, 16, 17, 20)], records=256, oob=3, stride=16)
    show("raw view + idxen, stride 0", "buffer_load_dword v4, v[2:3], s[4:7], 0 idxen offen", [(i, 4) for i in (0, 1, 2, 300)], records=256, oob=3, stride=0)
    # 4. structured (oob 0): index bound and offset-in-element bound, multi-dword partial
    show("structured oob0 stride 16", "buffer_load_dword v4, v[2:3], s[4:7], 0 idxen offen", [(i, o) for i in (0, 3, 4) for o in (0, 12, 14, 16)], records=4, oob=0, stride=16)
    show("structured oob0 x4 at off 8", "buffer_load_dwordx4 v[4:7], v[2:3], s[4:7], 0 idxen offen", [(i, o) for i in (0, 3, 4) for o in (0, 4, 8)], n=4, records=4, oob=0, stride=16)
    show("structured oob0 + soffset 8", "buffer_load_dword v4, v[2:3], s[4:7], s8 idxen offen", [(i, o) for i in (0, 3, 4) for o in (0, 4, 8, 12)], records=4, oob=0, stride=16, soffset=8)
    show("structured oob0 stride 0", "buffer_load_dword v4, v[2:3], s[4:7], 0 idxen offen", [(i, o) for i in (0, 1, 4) for o in (0, 4)], records=4, oob=0, stride=0)
    show("stride 1 oob0 (model's old view)", "buffer_load_dword v4, v[2:3], s[4:7], 0 idxen offen", [(i, o) for i in (0, 1) for o in (0, 1, 4, 8)], records=64, oob=0, stride=1)
    show("stride 1 oob0 offen only", "buffer_load_dword v4, v3, s[4:7], 0 offen", [(0, o) for o in (0, 1, 4, 8, 63, 64)], records=64, oob=0, stride=1)
    # 5. oob 1 and 2
    show("oob1 stride 16", "buffer_load_dword v4, v[2:3], s[4:7], 0 idxen offen", [(i, o) for i in (0, 3, 4) for o in (0, 16, 64)], records=4, oob=1, stride=16)
    show("oob2 records 0", "buffer_load_dword v4, v3, s[4:7], 0 offen", [(0, o) for o in (0, 4, 4096)], records=0, oob=2)
    show("oob2 records 1", "buffer_load_dword v4, v3, s[4:7], 0 offen", [(0, o) for o in (0, 4, 4096)], records=1, oob=2)
    # 6. sub-dword loads at a raw view's end (model: open)
    show("raw ubyte at end", "buffer_load_ubyte v4, v3, s[4:7], 0 offen", [(0, o) for o in (253, 254, 255, 256)], records=256, oob=3)
    show("raw ushort at end", "buffer_load_ushort v4, v3, s[4:7], 0 offen", [(0, o) for o in (252, 253, 254, 255, 256)], records=256, oob=3)
    # control: format 0 (invalid) on an untyped load
    show("control: format 0", "buffer_load_dword v4, v3, s[4:7], 0 offen", [(0, o) for o in (0, 4)], records=256, oob=3, fmt=0)
