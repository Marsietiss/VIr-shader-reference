"""sizes, levels, loads with a level, stores and atomics of one-level linear images, gfx1036 -> cases7"""
src=open("imgop.py").read().split('if __name__=="__main__":')[0]; exec(src)
rng=np.random.default_rng(31)
def whole(*hi): 
    r=np.zeros((N,8),np.uint32)
    for k,h in enumerate(hi): r[:,k]=np.where(rng.random(N)<.15,rng.choice([0xffffffff,h,h+1,0x7fffffff,0x80000000],N),rng.integers(0,h,N))
    return r
D2=DIM["2d"][1]
for dim,size in (("1d",(37,1,1)),("2d",(16,12,1)),("3d",(8,12,5)),("2da",(16,8,4)),("cube",(8,8,6))):
    n=DIM[dim][2]; i=whole(*[size[k] for k in range(n)],2); a="v[12:%d]"%(12+n)
    c="v[12:%d]"%(11+n) if n>1 else "v12"
    run(f"image_load.{dim}",f"image_load v[4:7], {c}, s[16:23] dmask:0xf dim:{DIM[dim][1]} unorm",i,dim,size,77,16)
    run(f"image_load_mip.{dim}",f"image_load_mip v[4:7], {a}, s[16:23] dmask:0xf dim:{DIM[dim][1]} unorm",i,dim,size,77,16)
    run(f"image_get_resinfo.{dim}",f"image_get_resinfo v[4:7], v12, s[16:23] dmask:0xf dim:{DIM[dim][1]} unorm",whole(3),dim,size,77,16)
    run(f"image_load_a16.{dim}",f"image_load v[4:7], {'v12' if n<3 else 'v[12:13]'}, s[16:23] dmask:0xf dim:{DIM[dim][1]} unorm a16",(lambda r:r)(whole(8*65537,4)),dim,size,77,16)
for fmt,tb in ((1,1),(2,1),(3,1),(4,1),(5,1),(6,1),(7,2),(8,2),(11,2),(12,2),(13,2),(14,2),(20,4),(21,4),(22,4),(23,4),(29,4),(30,4),(36,4),(50,4),(56,4),(57,4),(60,4),(61,4),(62,8),(63,8),(64,8),(65,8),(66,8),(71,8),(75,16),(76,16),(77,16)):
    run(f"image_load.f{fmt}",f"image_load v[4:7], v[12:13], s[16:23] dmask:0xf dim:{D2} unorm",whole(16,12),fmt=fmt,texel=tb)
    run(f"image_load_d16.f{fmt}",f"image_load v[4:5], v[12:13], s[16:23] dmask:0xf dim:{D2} unorm d16",whole(16,12),fmt=fmt,texel=tb)
    # stores: every lane its own texel (16 x 16), values of all kinds
    i=np.zeros((N,8),np.uint32); i[:,0]=np.arange(N)%16; i[:,1]=np.arange(N)//16; V=np.where(rng.random((N,4))<.3,rng.choice(np.array([0,0x3f800000,0xbf800000,0x7fc00000,0x7f800000,0xff800000,0x7f800001,0x3f000000,0x80000000,0xffffffff,0x40000000,1],np.uint32),(N,4)),np.where(rng.random((N,4))<.6,rng.uniform(-1.2,1.2,(N,4)).astype(np.float32).view(np.uint32),rng.integers(0,1<<32,(N,4),dtype=np.uint32))); i[:,2:6]=V
    for dm in ("0xf","0x1","0x3","0x8"):
        n=bin(int(dm,0)).count("1"); run(f"image_store.f{fmt}.{dm}",f"image_store {'v[14:%d]'%(13+n) if n>1 else 'v14'}, v[12:13], s[16:23] dmask:{dm} dim:{D2} unorm",i,size=(16,16,1),fmt=fmt,texel=tb,keep=True)
    run(f"image_store_mip.f{fmt}",f"image_store_mip v[15:18], v[12:14], s[16:23] dmask:0xf dim:{D2} unorm",np.concatenate([i[:,:2],np.zeros((N,1),np.uint32),i[:,2:6],i[:,7:]],1),size=(16,16,1),fmt=fmt,texel=tb,keep=True)
    run(f"image_store_d16.f{fmt}",f"image_store v[14:15], v[12:13], s[16:23] dmask:0xf dim:{D2} unorm d16",i,size=(16,16,1),fmt=fmt,texel=tb,keep=True)
for op in ("swap","cmpswap","add","sub","smin","umin","smax","umax","and","or","xor","inc","dec","fmin","fmax","fcmpswap"):
    for fmt in (20,21,22):
        i=np.zeros((N,8),np.uint32); i[:,0]=np.arange(N)%16; i[:,1]=np.arange(N)//16; i[:8,0]=99; i[:,2]=rng.integers(0,1<<32,N,dtype=np.uint32) if fmt!=22 else fb(rng.normal(0,2,N)); i[:,3]=rng.integers(0,5,N)
        n="v[14:15]" if "cmp" in op else "v14"; run(f"image_atomic_{op}.f{fmt}",f"image_atomic_{op} {n}, v[12:13], s[16:23] dmask:{'0x3' if 'cmp' in op else '0x1'} dim:{D2} unorm glc\n s_waitcnt vmcnt(0)\n v_mov_b32_e32 v4, v14",i,size=(16,16,1),fmt=fmt,texel=4,keep=True)
# the view's selects: loads (also outside the image), stores, sizes; a level that is none
for fmt,tb in ((22,4),(62,8),(64,8),(14,2),(56,4),(36,4),(71,8),(77,16),(20,4),(1,1)):
    for sel in ((4,5,0,1),(4,0,0,1),(6,5,4,7),(5,4,0,1),(4,4,4,1),(0,1,0,4),(7,6,5,4),(0,0,0,4)):
        q="%d%d%d%d"%sel; run(f"sel.load.f{fmt}.{q}",f"image_load v[4:7], v[12:13], s[16:23] dmask:0xf dim:{D2} unorm",whole(16,12),fmt=fmt,texel=tb,sel=sel)
        i=np.zeros((N,8),np.uint32); i[:,0]=np.arange(N)%16; i[:,1]=np.arange(N)//16; i[:,2:6]=fb(rng.uniform(-1.2,1.2,(N,4))) if fmt not in(62,20) else rng.integers(0,1<<32,(N,4),dtype=np.uint32)
        run(f"sel.store.f{fmt}.{q}",f"image_store v[14:17], v[12:13], s[16:23] dmask:0xf dim:{D2} unorm",i,size=(16,16,1),fmt=fmt,texel=tb,keep=True,sel=sel)
i=whole(16,12,3); i[:,3:7]=fb(rng.uniform(-1,1,(N,4))); i[:,0]=np.arange(N)%16; i[:,1]=np.arange(N)//16
run("image_store_mip.levels",f"image_store_mip v[15:18], v[12:14], s[16:23] dmask:0xf dim:{D2} unorm",i,size=(16,16,1),fmt=77,texel=16,keep=True)
for op,n in (("image_sample_lz",2),("image_gather4_lz",2)):
    for fmt,tb in ((1,1),(7,2),(13,2),(22,4),(36,4),(56,4),(71,8),(77,16)):
        for lin in (0,1):
            i=np.zeros((N,8),np.uint32); i[:,0]=uv(); i[:,1]=uv(); run(f"{op}.d16.f{fmt}.{'lin' if lin else 'pt'}",f"{op} v[4:5], v[12:13], s[16:23], s[24:27] dmask:{'0x1' if 'gather' in op else '0xf'} dim:{D2} d16",i,fmt=fmt,texel=tb,samp=ssharp(0,lin))
