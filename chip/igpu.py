"""Small runner for raw gfx1036 code on a Ryzen's integrated Radeon (HIP + comgr from the driver).

assemble(body, ...) -> code object; Gpu().run(code, kernarg bytes, buffers) -> buffers back.
One small dispatch at a time; nothing loops without an end.
"""
import ctypes as c, struct

S = r"C:\Windows\System32"
_g = c.CDLL(S + r"\amd_comgr_2.dll")
_h = c.CDLL(S + r"\amdhip64_6.dll")
U = c.c_uint64
ISA = b"amdgcn-amd-amdhsa--gfx1036"


def ck(n, r):
    if r:
        raise RuntimeError(f"{n} failed rc={r}")


def _data(kind, b, name):
    d = U(); ck("create", _g.amd_comgr_create_data(kind, c.byref(d)))
    ck("set", _g.amd_comgr_set_data(d, c.c_size_t(len(b)), b)); _g.amd_comgr_set_data_name(d, name); return d


def _set():
    s = U(); ck("set", _g.amd_comgr_create_data_set(c.byref(s))); return s


def _get(s, kind):
    n = c.c_size_t(); _g.amd_comgr_action_data_count(s, kind, c.byref(n))
    if not n.value:
        return None
    d = U(); _g.amd_comgr_action_data_get_data(s, kind, c.c_size_t(0), c.byref(d))
    z = c.c_size_t(); _g.amd_comgr_get_data(d, c.byref(z), None)
    b = c.create_string_buffer(z.value); _g.amd_comgr_get_data(d, c.byref(z), b); return b.raw


TEMPLATE = r'''
.amdgcn_target "amdgcn-amd-amdhsa--gfx1036"
.text
.globl t
.p2align 8
.type t,@function
t:
{body}
 s_endpgm
.Lend:
.size t,.Lend-t
.rodata
.p2align 6
.amdhsa_kernel t
 .amdhsa_kernarg_size {kargs}
 .amdhsa_user_sgpr_kernarg_segment_ptr 1
 .amdhsa_next_free_vgpr {vgprs}
 .amdhsa_next_free_sgpr {sgprs}
 .amdhsa_wavefront_size32 {w32}
 .amdhsa_float_denorm_mode_32 {den32}
 .amdhsa_float_denorm_mode_16_64 {den64}
 .amdhsa_float_round_mode_32 {round32}
 .amdhsa_float_round_mode_16_64 {round64}
 .amdhsa_ieee_mode {ieee}
 .amdhsa_dx10_clamp {clamp}
.end_amdhsa_kernel
.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.target: amdgcn-amd-amdhsa--gfx1036
amdhsa.kernels:
  - .name: t
    .symbol: t.kd
    .kernarg_segment_size: {kargs}
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: {wave}
    .sgpr_count: {sgprs}
    .vgpr_count: {vgprs}
    .max_flat_workgroup_size: 256
    .args:
      - {{.size: {kargs}, .offset: 0, .value_kind: by_value}}
...
.end_amdgpu_metadata
'''

_cache = {}


def assemble(body, kargs=64, vgprs=32, sgprs=32, wave=32, den32=3, den64=3, round32=0, round64=0, ieee=0, clamp=0):
    src = TEMPLATE.format(body=body, kargs=kargs, vgprs=vgprs, sgprs=sgprs, w32=int(wave == 32), wave=wave,
                          den32=den32, den64=den64, round32=round32, round64=round64, ieee=ieee, clamp=clamp).encode()
    if src in _cache:
        return _cache[src]
    i = U(); ck("info", _g.amd_comgr_create_action_info(c.byref(i)))
    ck("isa", _g.amd_comgr_action_info_set_isa_name(i, ISA)); _g.amd_comgr_action_info_set_logging(i, c.c_bool(True))
    a = _set(); _g.amd_comgr_data_set_add(a, _data(1, src, b"t.s"))
    rel = _set(); r = _g.amd_comgr_do_action(4, i, a, rel)  # 4 = assemble (comgr 2.9 numbering)
    obj = _get(rel, 7)
    if r or not obj:
        raise RuntimeError("assemble: " + (_get(rel, 5) or b"").decode(errors="replace")[:2000])
    exe = _set(); r = _g.amd_comgr_do_action(7, i, rel, exe)  # 7 = link to executable
    code = _get(exe, 8)
    if r or not code:
        raise RuntimeError("link: " + (_get(exe, 5) or b"").decode(errors="replace")[:2000])
    _cache[src] = code
    return code


class Gpu:
    def __init__(self):
        ck("init", _h.hipInit(0))
        n = c.c_int(); ck("count", _h.hipGetDeviceCount(c.byref(n)))
        name = c.create_string_buffer(256)
        self.dev = None
        for d in range(n.value):
            _h.hipDeviceGetName(name, 256, d)
            if b"Radeon" in name.value or b"AMD" in name.value:
                self.dev = d; self.name = name.value.decode(); break
        if self.dev is None:
            raise RuntimeError("no AMD device")
        ck("dev", _h.hipSetDevice(self.dev))

    def alloc(self, data):
        p = c.c_void_p(); ck("malloc", _h.hipMalloc(c.byref(p), c.c_size_t(len(data))))
        ck("up", _h.hipMemcpy(p, data, c.c_size_t(len(data)), 1)); return p

    def read(self, p, n):
        out = c.create_string_buffer(n); ck("down", _h.hipMemcpy(out, p, c.c_size_t(n), 2)); return out.raw

    def free(self, p):
        _h.hipFree(p)

    def run(self, code, kargs, block=32, grid=1):
        m = c.c_void_p(); ck("load", _h.hipModuleLoadData(c.byref(m), code))
        f = c.c_void_p(); ck("fn", _h.hipModuleGetFunction(c.byref(f), m, b"t"))
        kb = c.create_string_buffer(bytes(kargs), len(kargs))
        size = c.c_size_t(len(kargs))
        # HIP_LAUNCH_PARAM_BUFFER_POINTER = 1, _SIZE = 2, _END = 3
        extra = (c.c_void_p * 5)(c.c_void_p(1), c.cast(kb, c.c_void_p), c.c_void_p(2), c.cast(c.byref(size), c.c_void_p), c.c_void_p(3))
        ck("launch", _h.hipModuleLaunchKernel(f, grid, 1, 1, block, 1, 1, 0, None, None, extra))
        ck("sync", _h.hipDeviceSynchronize())
        _h.hipModuleUnload(m)


def vsharp(base, stride=0, records=0, oob=3, fmt=22, swizzle=0, add_tid=0):
    """gfx10 buffer descriptor: dst_sel xyzw, format (22 = 32_FLOAT), resource level 1."""
    w0 = base & 0xffffffff
    w1 = (base >> 32) & 0xffff | (stride & 0x3fff) << 16 | swizzle << 31
    w2 = records & 0xffffffff
    w3 = 4 | 5 << 3 | 6 << 6 | 7 << 9 | (fmt & 0x7f) << 12 | add_tid << 23 | 1 << 24 | (oob & 3) << 28
    return struct.pack("<4I", w0, w1, w2, w3)


def elf_text(code):
    """The .text bytes of a code object (the kernel 't' is its first symbol, at offset 0)."""
    shoff, = struct.unpack_from("<Q", code, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", code, 0x3A)
    secs = [struct.unpack_from("<IIQQQQ", code, shoff + k * shentsize) for k in range(shnum)]
    strtab = secs[shstrndx]
    names = code[strtab[4]:strtab[4] + strtab[5]]
    for name, _typ, _flags, _addr, off, size in secs:
        if names[name:names.index(b"\0", name)] == b".text":
            return code[off:off + size]
    raise RuntimeError("no .text")


KARG = 0x7000_0000_0000


def write_case(path, name, code, kargs, groups, mem, out, threads=(32, 1, 1), wave64=False, vgprs=32, float_mode=0xC0, lane_bytes=4):
    """groups: list of extra SGPRs after the kernarg pointer (e.g. [[0]] = one group, id 0).
    mem: [(addr, bytes)] the start memory besides the kernarg block; out: [(addr, chip bytes)]."""
    lines = [f"name {name}", f"wave64 {int(wave64)}", f"vgprs {vgprs}", "threads %d %d %d" % tuple(threads), "ids 1",
             f"float_mode {float_mode}", "code " + elf_text(code).hex()]
    for g in groups:
        lines.append("group " + " ".join(f"{w:x}" for w in [KARG & 0xffffffff, KARG >> 32] + list(g)))
    lines.append(f"mem {KARG:x} {bytes(kargs).hex()}")
    for a, b in mem:
        lines.append(f"mem {a:x} {bytes(b).hex()}")
    for a, b in out:
        lines.append(f"out {a:x} {bytes(b).hex()}")
    lines.append(f"lane_bytes {lane_bytes}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
