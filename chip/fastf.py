"""the filter's adder in whole numbers: terms (texel bits, weight in 2^-wb)"""
def dec(b): e=b>>23&255; m=(b&0x7fffff)|0x800000 if e else 0; return (-m if b>>31 else m),max(e,1)-150
def f32(s,e):
    if s==0: return 0
    n=abs(s); k=n.bit_length()-24
    if k>0:
        r=n>>k; rem=n&((1<<k)-1); h=1<<(k-1); r+= rem>h or (rem==h and r&1); n=r; e+=k
        if n>>24: n>>=1; e+=1
    else: n<<=-k; e+=k
    x=e+150; assert 0<x<255; return (0x80000000 if s<0 else 0)|x<<23|n&0x7fffff
def adder(terms,wb,G=34,R=28,tie="even"):
    P=[]
    for b,w in terms:
        m,e=dec(b)
        if m*w: P.append((m*w,e-wb))
    i=0
    while i<len(P):
        j=next((j for j in range(i) if P[j][0]==-P[i][0] and P[j][1]==P[i][1]),None)
        if j is not None: P.pop(i); P.pop(j); i=0
        else: i+=1
    if not P: return 0
    top=max(abs(m).bit_length()-1+e for m,e in P); g=top-G; s=0
    for m,e in P: s+= m<<(e-g) if e>=g else m>>(g-e)
    if s==0: return 0
    r=max(top,abs(s).bit_length()-1+g)-R-g; h=1<<(r-1); q=s>>r; rem=s&((1<<r)-1); q+= rem>h or (rem==h and (q&1 if tie=="even" else 1))
    return f32(q,g+r)
