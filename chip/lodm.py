import numpy as np
BASE=np.array([2,177,332,473,601,719,829,931]); SLOPE=np.array([176,155,142,129,119,110,102,95])  # quarters of a 256th
LN=np.array([[256,16],[250,56],[238,96],[221,130],[197,164]])
up=lambda v:np.floor(v+.5); away=lambda v:np.sign(v)*np.floor(np.abs(v)+.5)
def hyp(x,y):
    x,y=abs(x),abs(y); M,N=np.maximum(x,y),np.minimum(x,y); return np.floor(np.max([p*M+q*N for p,q in LN],0)/256+.5)
def axis(x,y,size):
    """the two steps of one axis -> integers (11 bits) times the size 1..2, exponent"""
    e=np.frexp(np.maximum(abs(x),abs(y)))[1]; s=np.ldexp(1.,11-e); w,ew=np.frexp(float(size)); w=np.floor(w*2048)
    a,b=(up(np.clip(away(v*s),-2047,2047)*w/1024) for v in (x,y)); return a,b,np.where((x==0)&(y==0),-9999,e+ew-1)
def level(D,E,size):
    """normalised steps (n,2) -> raw level in 256ths"""
    ux,uy,eu=axis(D[:,0],E[:,0],size[0]); vx,vy,ev=axis(D[:,1],E[:,1],size[1]); e=np.maximum(eu,ev); sh=lambda v,q:up(v*np.ldexp(1.,np.maximum(q-e,-60)))
    ux,uy,vx,vy=sh(ux,eu),sh(uy,eu),sh(vx,ev),sh(vy,ev); s=np.floor((hyp(ux+vy,uy-vx)+hyp(ux-vy,uy+vx))/2)
    z=s==0; m,q=np.frexp(np.where(z,1,s)); t=(m*8192).astype(int)-4096; i=t>>9; return np.where(z|(e<-9000),0,(q+e-12)*256+((BASE[i]*512+SLOPE[i]*(t&511))>>11))
def parts(D,E,size):
    """-> |p|, |q| as integers and the exponent"""
    ux,uy,eu=axis(D[:,0],E[:,0],size[0]); vx,vy,ev=axis(D[:,1],E[:,1],size[1]); e=np.maximum(eu,ev); sh=lambda v,q:up(v*np.ldexp(1.,np.maximum(q-e,-60)))
    ux,uy,vx,vy=sh(ux,eu),sh(uy,eu),sh(vx,ev),sh(vy,ev); return hyp(ux+vy,uy-vx),hyp(ux-vy,uy+vx),e
def logz(s,e,zero=0):
    z=(s==0); m,q=np.frexp(np.where(z,1,s)); t=np.floor(m*8192).astype(int)-4096; i=t>>9; return np.where(z,zero,(q+e-12)*256+((BASE[i]*512+SLOPE[i]*(t&511))>>11))
