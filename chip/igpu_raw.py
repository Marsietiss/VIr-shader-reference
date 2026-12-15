import ctypes as c, struct
S=r"C:\Windows\System32"
g=c.CDLL(S+r"\amd_comgr_2.dll"); h=c.CDLL(S+r"\amdhip64_6.dll")
U=c.c_uint64
def ck(n,r):
    if r: raise SystemExit(f"{n} failed rc={r}")
ASM=r'''
.amdgcn_target "amdgcn-amd-amdhsa--gfx1036"
.text
.globl t
.p2align 8
.type t,@function
t:
 s_load_dwordx2 s[2:3], s[0:1], 0x0
 v_lshlrev_b32_e32 v0, 4, v0
 s_waitcnt lgkmcnt(0)
 global_load_dword v1, v0, s[2:3]
 global_load_dword v2, v0, s[2:3] offset:4
 s_waitcnt vmcnt(0)
 .long 0x0E060501
 v_mul_f32_e32 v4, v1, v2
 global_store_dword v0, v3, s[2:3] offset:8
 global_store_dword v0, v4, s[2:3] offset:12
 s_endpgm
.Lend:
.size t,.Lend-t
.rodata
.p2align 6
.amdhsa_kernel t
 .amdhsa_kernarg_size 8
 .amdhsa_user_sgpr_kernarg_segment_ptr 1
 .amdhsa_next_free_vgpr 8
 .amdhsa_next_free_sgpr 8
 .amdhsa_wavefront_size32 1
 .amdhsa_float_denorm_mode_32 3
.end_amdhsa_kernel
.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.target: amdgcn-amd-amdhsa--gfx1036
amdhsa.kernels:
  - .name: t
    .symbol: t.kd
    .kernarg_segment_size: 8
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: 32
    .sgpr_count: 8
    .vgpr_count: 8
    .max_flat_workgroup_size: 64
    .args:
      - {.size: 8, .offset: 0, .value_kind: global_buffer, .address_space: global}
...
.end_amdgpu_metadata
'''.encode()
def mk(kind,b,name):
    d=U(); ck("create",g.amd_comgr_create_data(kind,c.byref(d)))
    ck("set",g.amd_comgr_set_data(d,c.c_size_t(len(b)),b)); g.amd_comgr_set_data_name(d,name); return d
def newset():
    s=U(); ck("set",g.amd_comgr_create_data_set(c.byref(s))); return s
def get(s,kind):
    n=c.c_size_t(); g.amd_comgr_action_data_count(s,kind,c.byref(n))
    if not n.value: return None
    d=U(); g.amd_comgr_action_data_get_data(s,kind,c.c_size_t(0),c.byref(d))
    z=c.c_size_t(); g.amd_comgr_get_data(d,c.byref(z),None); b=c.create_string_buffer(z.value); g.amd_comgr_get_data(d,c.byref(z),b); return b.raw
i=U(); ck("info",g.amd_comgr_create_action_info(c.byref(i)))
ck("isa",g.amd_comgr_action_info_set_isa_name(i,b"amdgcn-amd-amdhsa--gfx1036")); g.amd_comgr_action_info_set_logging(i,c.c_bool(True))
a=newset(); g.amd_comgr_data_set_add(a,mk(1,ASM,b"t.s")); o=newset(); x=newset()

mj,mn=c.c_size_t(),c.c_size_t(); g.amd_comgr_get_version(c.byref(mj),c.byref(mn)); print("comgr",mj.value,mn.value)
rel=None
for k in range(0,20):
    y=newset(); r=g.amd_comgr_do_action(k,i,a,y); ks=[(kd,len(get(y,kd))) for kd in range(1,17) if get(y,kd)]
    b=get(y,7)
    print("src action",k,"rc",r,ks,(get(y,5) or b"")[:200])
    if b and b[:4]==b"\x7fELF": rel=y; break
code=None
if rel:
    for k in range(0,20):
        y=newset(); r=g.amd_comgr_do_action(k,i,rel,y)
        if get(y,8): code=get(y,8); print("link action",k); break
        if r==0 or get(y,5): print("rel action",k,"rc",r,(get(y,5) or b"")[:200])
if not code: raise SystemExit("no code object")
print("code object",len(code),"bytes")
ck("init",h.hipInit(0)); ck("dev",h.hipSetDevice(0))
m=c.c_void_p(); ck("load",h.hipModuleLoadData(c.byref(m),code)); f=c.c_void_p(); ck("fn",h.hipModuleGetFunction(c.byref(f),m,b"t"))
inf=float("inf"); cases=[(2.0,3.5),(0.0,inf),(-0.0,inf),(1e-40,1.0),(inf,1.0),(-1.5,0.0)]*11
cases=cases[:64]; raw=b"".join(struct.pack("<ffII",p,q,0xdead,0xdead) for p,q in cases)
p=c.c_void_p(); ck("malloc",h.hipMalloc(c.byref(p),c.c_size_t(len(raw)))); ck("up",h.hipMemcpy(p,raw,c.c_size_t(len(raw)),1))
args=(c.c_void_p*1)(c.cast(c.byref(p),c.c_void_p))
ck("launch",h.hipModuleLaunchKernel(f,1,1,1,64,1,1,0,None,args,None)); ck("sync",h.hipDeviceSynchronize())
out=c.create_string_buffer(len(raw)); ck("down",h.hipMemcpy(out,p,c.c_size_t(len(raw)),2))
R=[struct.unpack_from("<ffII",out.raw,k*16) for k in range(64)]
for r in R[:6]: print(r[0],"x",r[1],"| raw word mul_legacy %08x | ordinary mul %08x"%r[2:])
print("all 64 written:",all(r[2]!=0xdead and r[3]!=0xdead for r in R))
