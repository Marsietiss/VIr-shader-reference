from f6 import *
def canc(rng,n):
    x=rng.uniform(1,2,80); e=2.0**-rng.integers(0,4,80); y=x*e*rng.uniform(.5,1,80); z=-(x+y)*(1+rng.normal(0,1,80)*2.0**-rng.integers(1,12,80)); T=np.stack([x,y,z],1)*rng.choice([1,-1],80)[:,None]
    return np.take_along_axis(T,np.array([rng.permutation(3) for _ in range(80)]),1).astype(np.float32).view(np.uint32)
if __name__=="__main__":
    L=corner(22,21,90,canc); R=[]
    for kind in ("plain+3","3+plain"):
        for order in ((0,1,2),(1,2,0),(0,2,1)): R.append((sum(build(r,kind,order,False,"no")==r[6] for r in L),kind,order))
    R.sort(reverse=True,key=lambda r:r[0]); print(len(L),R)
    # R8: what the passes give, in 2^-32 x texel
    L=corner(1,5,12,lambda rng,n:rng.integers(0,256,(80,3)).astype(np.uint8)); np.save("quick/corner8.npy",np.array(L,np.int64)); print(len(L))
