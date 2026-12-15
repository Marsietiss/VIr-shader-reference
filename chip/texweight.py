"""TRANSLATOR-2 item 3 (ec40c284, 731a3917): the four weights of a two-axis LINEAR sample on gfx1036 (RDNA2, the console's family).
Images 64x64 R32_FLOAT whose texel (i, j) holds i, j, i*j: the three samples of one place give fx, fy and the weight w11 of the corner (1,1).
Asks whether w11 is fx*fy exactly or rounded, and how. Run: python -I texweight.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import texprobe as T
W=H=64; PER=4096
rng=np.random.default_rng(7); at=rng.uniform(0.02,0.98,(PER,2)).astype(np.float32)
j,i=np.mgrid[0:H,0:W].astype(np.float32)
def go(name,t): return T.run(name,T.SAMPLE,t.astype(np.float32).tobytes(),W,H,22,[(float(a),float(b)) for a,b in at],case=False)[:PER,0].view(np.float32).astype(np.float64)
x,y=go("w-x",i),go("w-y",j); fi,fj=np.floor(x),np.floor(y); a,b=(x-fi)*256,(y-fj)*256
# one corner alone lit: checkerboards by the corner's parity give each weight with no large numbers
w={}
for c in range(4):
    cx,cy=c&1,c>>1
    out=np.zeros(PER)
    for px in (0,1):
        for py in (0,1):
            g=go(f"w-{c}{px}{py}",((i%2==px)&(j%2==py)).astype(np.float32)); m=((fi+cx)%2==px)&((fj+cy)%2==py); out[m]=g[m]
    w[c]=out*65536
A={0:(256-a)*(256-b),1:a*(256-b),2:(256-a)*b,3:a*b}
print("places whole 256ths:",np.mean(a==np.round(a)),np.mean(b==np.round(b)))
for c in range(4):
    d=w[c]-A[c]; print(f"corner {c}: exact product {np.mean(d==0):.4f}; off by at most {np.abs(d).max():.3f}/65536; multiples of 256: {np.mean(w[c]%256==0):.4f}")
print("sum of the four is 1:",np.mean(sum(w.values())==65536))
