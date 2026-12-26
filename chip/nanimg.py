"""NaNs, denormals and infinities through a point sample and a load, by format (cases4)."""
import os, struct, sys

import numpy as np, texprobe as T, teximg as X
T.CASES=os.path.join(T.HERE,"cases4"); rng=np.random.default_rng(11); w=h=8
print("device",T.gpu.name)
sp=np.array([0x7fc00000,0xffc00000,0x7f800001,0xff800001,0x7fffffff,0xffffffff,0x7fa12345,0xffd54321,0x7f800000,0xff800000,1,0x80000001,0x007fffff,0x80000000,0,0x3f800000],np.uint32)
for fmt,n in ((22,1),(64,2),(74,3),(77,4)):
    d=rng.choice(sp,w*h*n).astype(np.uint32).tobytes(); tex=X.padded_rows(d,w*4*n,h)
    cen=[((x+.5)/w,(y+.5)/h) for y in range(h) for x in range(w)]; ints=[(struct.unpack("<f",struct.pack("<I",x))[0],struct.unpack("<f",struct.pack("<I",y))[0]) for y in range(h) for x in range(w)]
    T.run(f"nan-f{fmt}-sample",T.SAMPLE,tex,w,h,fmt,cen,clamp=2,linear=False); T.run(f"nan-f{fmt}-load",X.LOAD,tex,w,h,fmt,ints)
for fmt,n in ((13,1),(29,2),(71,4)):
    d=(rng.integers(0,1<<10,w*h*n)|rng.choice([0x7c00,0xfc00,0,0x8000],w*h*n)).astype(np.uint16).tobytes(); tex=X.padded_rows(d,w*2*n,h)
    T.run(f"nan-f{fmt}-sample",T.SAMPLE,tex,w,h,fmt,cen,clamp=2,linear=False); T.run(f"nan-f{fmt}-load",X.LOAD,tex,w,h,fmt,ints)
