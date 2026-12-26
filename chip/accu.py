import numpy as np; from fastf import dec,f32
def prods(T,wb): return [(dec(b)[0]*w,dec(b)[1]-wb) for b,w in T if w and dec(b)[0]]
def flo(n,k): return n<<k if k>=0 else n>>-k
def run(P,G=34,R=28,carry=True,midround=False):
    """P: (whole number, exponent of its unit), in the order they are added"""
    s,top=0,None
    for n,e in P:
        if n==0: continue
        t=abs(n).bit_length()-1+e
        if s==0: top=t; s=flo(n,e-(t-G)); continue
        T=max(top,t); s=flo(s,top-T)+flo(n,e-(T-G)); top=T
        if s==0: continue
        if carry and abs(s).bit_length()-1>G: s>>=1; top+=1
        if midround: pass
    if s==0: return 0
    k=G-R; a=s>>k; rem=s&((1<<k)-1); h=1<<(k-1); a+= rem>h or (rem==h and a&1)
    return f32(a,top-R)
if __name__=="__main__":
    d=np.load("quick/cancel22b.npy"); W=(21846,21845,21845); C={}
    for nm,o in {"a b o":(1,2,0),"b a o":(2,1,0),"o a b":(0,1,2),"o b a":(0,2,1)}.items():
        for c in (True,False):
            bad=[]
            for r in d:
                P=prods([(int(r[k]),W[k]) for k in o],16)
                if run(P,carry=c)!=int(r[3]): bad.append(r)
            C[(nm,c)]=len(bad)
            if nm=="a b o" and c: np.save("quick/left.npy",np.array(bad))
    print(C)
