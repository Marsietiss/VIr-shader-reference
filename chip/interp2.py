"""v_interp_* on gfx1036 from a compute program: the attributes are put where the chip reads them (attr*0x30: channel c's P0 at 8c, P10 at 8c+4, P20 at 0x20+4c)"""
import struct,sys,numpy as np,igpu
from igpu import Gpu,assemble,write_case
G=Gpu(); assert "Radeon" in G.name; print(G.name)
igpu.TEMPLATE=igpu.TEMPLATE.replace(" .amdhsa_user_sgpr_kernarg_segment_ptr 1\n"," .amdhsa_user_sgpr_kernarg_segment_ptr 1\n .amdhsa_group_segment_fixed_size 4096\n .amdhsa_workgroup_processor_mode 0\n").replace(".group_segment_fixed_size: 0",".group_segment_fixed_size: 4096")
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 1)
F32=np.array([0,0x80000000,1,0x807fffff,0x7fffff,0x800000,0x80800001,0x3f800000,0xbf800000,0x3f000000,0x3f7fffff,0x3f800001,0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,0x7fc00000,0xffc00001,0x7f800001,0x40490fdb],np.uint32)
F16=np.array([0,0x8000,1,0x83ff,0x3ff,0x400,0x3c00,0xbc00,0x3800,0x3bff,0x3c01,0x7bff,0xfbff,0x7c00,0xfc00,0x7e00,0xfe01,0x7c01],np.uint32)
def f32(n,special=.25):
    r=(rng.normal(0,1,n)*2.0**rng.integers(-8,9,n)).astype(np.float32).view(np.uint32).copy(); q=rng.random(n)<special; r[q]=rng.choice(F32,q.sum()); q=rng.random(n)<.05; r[q]=rng.integers(0,1<<32,q.sum(),dtype=np.uint32); return r
def f16(n,special=.2):
    h=lambda: np.where(rng.random(n)<special,rng.choice(F16,n),np.where(rng.random(n)<.3,rng.integers(0,1<<16,n,dtype=np.uint32),(rng.normal(0,1,n)*2.0**rng.integers(-5,6,n)).astype(np.float16).view(np.uint16)))
    return h().astype(np.uint32)|h().astype(np.uint32)<<16
A=8
def hi_dst(elf):
    """v_interp_p2_f16 into the upper half (op_sel bit 3): the assembler has no word for it"""
    a=bytearray(elf)
    for k in range(0,len(a)-4,4):
        w=struct.unpack_from('<I',a,k)[0]
        if w>>16==0xd75a: struct.pack_into('<I',a,k,w|0x4000); hi_dst.n+=1
    return bytes(a)
hi_dst.n=0
def case(nm,one,kind,wave=32,nout=4,mode32=0,patch=None):
    """one(attr text, out reg) -> instructions; weights in v11, v12; four results a case row, 8 rows"""
    n=256; P=(f16 if kind==16 else f32)(A*12,).reshape(A,3,4); w=np.stack([f32(n,.15),f32(n,.15)],1); w[:,0]=np.where(rng.random(n)<.6,rng.random(n).astype(np.float32).view(np.uint32),w[:,0]); w[:,1]=np.where(rng.random(n)<.6,rng.random(n).astype(np.float32).view(np.uint32),w[:,1])
    L=np.zeros(1024,np.uint32)
    for a in range(A):
        for c in range(4): L[a*12+2*c]=P[a,0,c]; L[a*12+2*c+1]=P[a,1,c]; L[a*12+8+c]=P[a,2,c]
    body=""" s_load_dwordx4 s[4:7], s[0:1], 0x0
 s_waitcnt lgkmcnt(0)
 s_mov_b32 m0, -1
 v_lshlrev_b32_e32 v10, 2, v0
 global_load_dword v2, v10, s[6:7]
 v_lshlrev_b32_e32 v3, 3, v0
 global_load_dwordx2 v[11:12], v3, s[6:7] offset:1024
 s_waitcnt vmcnt(0)
 ds_write_b32 v10, v2
 s_waitcnt lgkmcnt(0)
 s_barrier
 s_mov_b32 m0, 0
"""+f" v_mul_u32_u24_e32 v10, {A*16}, v0\n"
    for a in range(A):
        body+=" v_mov_b32_e32 v6, 0x7777\n v_mov_b32_e32 v7, 0x7777\n v_mov_b32_e32 v8, 0x7777\n v_mov_b32_e32 v9, 0x7777\n"+"".join(one(f"attr{a}.{'xyzw'[c]}",f"v{6+c}") for c in range(4))+f" global_store_dwordx4 v10, v[6:9], s[4:5] offset:{a*16}\n"
    try: c=assemble(body,kargs=16,sgprs=32,wave=wave,den32=mode32,den64=3,clamp=1)
    except RuntimeError as e: print("NOT BUILT",nm,str(e).split("error:")[-1][:90].strip()); return
    if patch: c=patch(c); print('patched',patch.n)
    inp=L[:256].tobytes()+w.tobytes(); i=G.alloc(inp); sz=n*A*16; o=G.alloc(b"\0"*sz); k=struct.pack("<QQ",o.value,i.value); G.run(c,k,block=n,grid=1); out=G.read(o,sz)
    f=f"cases6/{nm}.case"; write_case(f,nm,c,k,[[]],[(i.value,inp),(o.value,b"\0"*sz)],[(o.value,out)],threads=(n,1,1),wave64=wave==64,lane_bytes=16,float_mode=0xc0|(mode32*0x30))
    open(f,"a").write("lds_bytes 4096\n"+"".join("param "+" ".join("%x"%v for v in P[a].reshape(-1))+"\n" for a in range(A))); G.free(i); G.free(o)
if __name__=="__main__":
  for w in (32,64):
    case(f"v_interp_mov_f32.w{w}",lambda a,d:f" v_interp_mov_f32 {d}, {['p0','p10','p20'][int(d[1:])%3]}, {a}\n",32,w)
    case(f"v_interp_p1_f32.w{w}",lambda a,d:f" v_interp_p1_f32 {d}, v11, {a}\n",32,w)
    case(f"v_interp_p1p2_f32.w{w}",lambda a,d:f" v_interp_p1_f32 {d}, v11, {a}\n v_interp_p2_f32 {d}, v12, {a}\n",32,w)
    case(f"v_interp_p2_f32.w{w}",lambda a,d:f" v_mov_b32_e32 {d}, v11\n v_interp_p2_f32 {d}, v12, {a}\n",32,w)
    for h in (""," high"):
        t=h.strip() or "low"
        case(f"v_interp_p1ll_f16.{t}.w{w}",lambda a,d:f" v_interp_p1ll_f16 {d}, v11, {a}{h}\n",16,w)
        case(f"v_interp_p2_f16.{t}.w{w}",lambda a,d:f" v_interp_p2_f16 {d}, v12, {a}, v11{h}\n",16,w)
        case(f"v_interp_p1p2_f16.{t}.w{w}",lambda a,d:f" v_interp_p1ll_f16 v5, v11, {a}{h}\n v_interp_p2_f16 {d}, v12, {a}, v5{h}\n",16,w)
        case(f"v_interp_p1lv_f16.{t}.w{w}",lambda a,d:f" v_interp_p1lv_f16 {d}, v11, {a}, v12{h}\n",16,w)
  case("v_interp_p1ll_f16.mods",lambda a,d:f" v_interp_p1ll_f16 {d}, -|v11|, {a} clamp mul:2\n",16)
  case("v_interp_p1ll_f16.neg",lambda a,d:f" v_interp_p1ll_f16 {d}, -v11, {a}\n",16)
  case("v_interp_p2_f16.neg",lambda a,d:f" v_interp_p2_f16 {d}, -v12, {a}, -v11\n",16)
  case("v_interp_p2_f16.clamp",lambda a,d:f" v_interp_p2_f16 {d}, v12, {a}, v11 clamp\n",16)
  case("v_interp_p1lv_f16.neg",lambda a,d:f" v_interp_p1lv_f16 {d}, -v11, {a}, -|v12| high\n",16)
  case("v_interp_p1p2_f16.hi16",lambda a,d:f" v_interp_p1ll_f16 v5, v11, {a}\n v_interp_p2_f16 {d}, v12, {a}, v5\n",16,patch=hi_dst)
  case("v_interp_p1p2_f16.hihi",lambda a,d:f" v_interp_p1ll_f16 v5, v11, {a} high\n v_interp_p2_f16 {d}, v12, {a}, v5 high\n",16,patch=hi_dst)
