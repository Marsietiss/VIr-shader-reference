"""image instructions on one-level linear images, gfx1036: every sample / gather form, stores, sizes, load_mip, atomics -> cases7"""
import struct,sys,ctypes,numpy as np,igpu
from igpu import Gpu,assemble,write_case
G=Gpu(); assert "Radeon" in G.name; print(G.name); rng=np.random.default_rng(12); N=256
BIG=G.alloc(b"\0"*(1<<20)); BASE=(BIG.value+255)//256*256
DIM={"2d":(9,"SQ_RSRC_IMG_2D",2),"3d":(10,"SQ_RSRC_IMG_3D",3),"2da":(13,"SQ_RSRC_IMG_2D_ARRAY",3),"cube":(11,"SQ_RSRC_IMG_CUBE",3),"1d":(8,"SQ_RSRC_IMG_1D",1)}
def tsharp(w,h,d,fmt,typ,sel=(4,5,6,7)):
    a=BASE>>8; return struct.pack("<8I",a&0xffffffff,(a>>32)&0xff|fmt<<20|((w-1)&3)<<30,((w-1)>>2)&0xfff|(h-1)<<14|1<<31,sel[0]|sel[1]<<3|sel[2]<<6|sel[3]<<9|typ<<28,d-1,0,0,0)
def ssharp(clamp=0,lin=1,cmp=0,w1=0xfff<<12,border=0): return struct.pack("<4I",clamp|clamp<<3|clamp<<6|cmp<<12,w1,lin<<20|lin<<22,border<<30)
def run(nm,ins,inp,dim="2d",size=(16,16,1),fmt=22,texel=4,tex=None,samp=None,sel=(4,5,6,7),save=True,keep=False,wave=32,folder="cases7"):
    """inp: (256, 8) dwords -> v[12:19]; the result v[4:7]; the image is shown too after a store (keep)"""
    w,h,d=size; pitch=(w*texel+255)//256*256; sz=pitch*h*d
    if tex is None:
        t=np.zeros((d*h,pitch//4),np.uint32); n=w*texel//4 or 1
        t[:,:n]=(rng.normal(0,1,(d*h,n))*2).astype(np.float32).view(np.uint32) if fmt in(22,77) else rng.integers(0,1<<32,(d*h,n),dtype=np.uint32); tex=t.tobytes()
    body=f""" s_load_dwordx4 s[8:11], s[0:1], 0x0
 s_load_dwordx8 s[16:23], s[0:1], 0x10
 s_load_dwordx4 s[24:27], s[0:1], 0x30
 v_lshlrev_b32_e32 v10, 5, v0
 v_lshlrev_b32_e32 v11, 4, v0
 s_waitcnt lgkmcnt(0)
 global_load_dwordx4 v[12:15], v10, s[10:11]
 global_load_dwordx4 v[16:19], v10, s[10:11] offset:16
 v_mov_b32_e32 v4, 0x7777
 v_mov_b32_e32 v5, 0x7777
 v_mov_b32_e32 v6, 0x7777
 v_mov_b32_e32 v7, 0x7777
 s_waitcnt vmcnt(0)
 {ins}
 s_waitcnt vmcnt(0)
 global_store_dwordx4 v11, v[4:7], s[8:9]
"""
    try: c=assemble(body,kargs=64,sgprs=40,wave=wave,den32=0,den64=3,clamp=1)
    except RuntimeError as e: print("NOT BUILT",nm,ins,str(e).split("error:")[-1][:90].strip()); return None
    up=G.alloc(tex); igpu._h.hipMemcpy(ctypes.c_void_p(BASE),up,ctypes.c_size_t(len(tex)),3); G.free(up)
    ib=np.asarray(inp,np.uint32).tobytes(); i=G.alloc(ib); o=G.alloc(b"\0"*(16*N)); k=struct.pack("<QQ",o.value,i.value)+tsharp(w,h,d,fmt,DIM[dim][0],sel)+(samp or ssharp())
    G.run(c,k,block=N,grid=1); out=G.read(o,16*N); outs=[(o.value,out)]
    if keep: outs.append((BASE,G.read(ctypes.c_void_p(BASE),len(tex))))
    if save: write_case(f"{folder}/{nm}.case",nm,c,k,[[]],[(i.value,ib),(o.value,b"\0"*(16*N)),(BASE,tex)],outs,threads=(N,1,1),wave64=wave==64,lane_bytes=16)
    G.free(i); G.free(o); return np.frombuffer(out,"<u4").reshape(-1,4)
def fb(x): return np.asarray(x,np.float32).view(np.uint32)
def uv(lo=-1,hi=2): return fb(rng.uniform(lo,hi,N))
def off(): return (rng.integers(0,64,N)|rng.integers(0,64,N)<<8|rng.integers(0,64,N)<<16).astype(np.uint32)
def lod(): return fb(np.where(rng.random(N)<.2,rng.choice([np.nan,np.inf,-np.inf,0,-5,20],N),rng.normal(0,4,N)))
def grad(): return fb(np.where(rng.random(N)<.1,rng.choice([np.nan,np.inf,0,1e-30,100],N),rng.normal(0,1,N)*2.0**rng.integers(-8,3,N)))
def regs(flags,dim):
    n=DIM[dim][2]; g={"3d":3,"1d":1}.get(dim,2); R=[]
    if "o" in flags: R.append(off())
    if "b" in flags: R.append(lod())
    if "c" in flags: R.append(uv())
    if "d" in flags or "cd" in flags: R+= [grad() for _ in range(2*g)]
    c=[uv() for _ in range(n)]
    if dim=="cube": c=[uv(1,2),uv(1,2),fb(rng.integers(0,6,N))]
    if dim=="2da": c[2]=uv(-1,5)
    R+=c
    if "l" in flags or "cl" in flags: R.append(lod())
    return R
def form(op,flags,dim,lin,fmt=77,texel=16,dm="0xf",wave=32,clampm=0,cmp=0):
    nm=f"{op}{''.join('_'+f for f in flags)}"; R=regs(flags,dim)
    if len(R)>13: return
    if len(R)>8: return print("too many registers",nm,dim)
    inp=np.zeros((N,8),np.uint32)
    for k,r in enumerate(R): inp[:,k]=r
    size={"2d":(16,12,1),"3d":(8,12,5),"2da":(16,8,4),"cube":(8,8,6),"1d":(37,1,1)}[dim]; a="v[12:%d]"%(11+len(R)) if len(R)>1 else "v12"
    n=4 if op=="image_gather4" else bin(int(dm,0)).count("1")
    if "c" in flags and fmt==77: fmt,texel=22,4
    run(f"{nm}.{dim}.{'lin' if lin else 'pt'}{'.w64' if wave==64 else ''}{'.f%d'%fmt if fmt not in(77,22) else ''}",f"{nm} {'v[4:%d]'%(3+n) if n>1 else 'v4'}, {a}, s[16:23], s[24:27] dmask:{dm} dim:{DIM[dim][1]}",inp,dim,size,fmt,texel,samp=ssharp(clampm,lin,cmp),wave=wave)
F=[[],["l"],["lz"],["b"],["d"],["cl"],["b","cl"],["d","cl"],["o"],["l","o"],["lz","o"],["b","o"],["cl","o"],["d","o"],["c"],["c","l"],["c","lz"],["c","b"],["c","d"],["c","o"],["c","l","o"],["c","lz","o"]]
if __name__=="__main__":
    for fl in F:
        for dim in ("2d","3d","2da","1d","cube"):
            for lin in (0,1):
                if "c" in fl and dim in("3d","cube"): continue
                if "o" in fl and dim=="cube": continue
                form("image_sample",fl,dim,lin,dm="0x1" if "c" in fl else "0xf",cmp=3)
        if "d" not in fl:
            for dim in ("2d","2da","cube"):
                if "o" in fl and dim=="cube": continue
                for dm in ("0x1",)+(("0x8",) if dim=="2d" and "c" not in fl else ()): 
                    form("image_gather4",fl,dim,1,dm=dm,cmp=3)
