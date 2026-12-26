from f5 import *
import itertools
def build(rec,kind,order,al,where):
    X,wm=terms(rec); c=(21846,21845,21845); G=[]
    if kind=="three": G=[[(x,w*c[p]+(wm*c[p] if q==p else 0)) for q,(x,w) in enumerate(X)] for p in order]
    elif kind=="three-sep": G=[[(x,w*c[p]) for x,w in X]+[(X[p][0],wm*c[p])] for p in order]
    elif kind=="plain+3": G=[[(x,w*65536) for x,w in X]]+[[(X[p][0],wm*c[p])] for p in order]
    elif kind=="3+plain": G=[[(X[p][0],wm*c[p])] for p in order]+[[(x,w*65536) for x,w in X]]
    elif kind=="single": G=[[(X[p][0],X[p][1]*65536+wm*c[p])] for p in order]
    if al and where=="all":
        top=max([b>>23&255 for g in G for b,w in g if w and b&0x7fffffff] or [0])
        G=[[(b if b&0x7fffffff==0 else 0 if top-(b>>23&255)+3>=24 else b&~((1<<(top-(b>>23&255)+3))-1),w) for b,w in g] for g in G]
    elif al and where=="pass": G=[halves(g) for g in G]
    return accu.run([unit(g,32) for g in G])
if __name__=="__main__":
    import sys
    H=corner(13,4,10,r16); Fl=corner(22,4,10,r32)
    for L,nm,al in ((H,"half",True),(Fl,"f32",False)):
        R=[]
        for kind in ("three","three-sep","plain+3","3+plain","single"):
            for order in itertools.permutations(range(3)):
                for wh in (("pass","all","no") if al else ("no",)): R.append((sum(build(r,kind,order,al,wh)==r[6] for r in L),kind,order,wh))
        R.sort(reverse=True,key=lambda r:r[0]); print(nm,len(L),R[:5],R[-1])
