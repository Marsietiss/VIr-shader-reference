import numpy as np, os
H=os.path.dirname(os.path.abspath(__file__))
def load(name, folder="cases2"):
    mem=[];out=None
    for l in open(os.path.join(H,folder,name+".case")):
        w=l.split()
        if w[0]=="mem": mem.append(bytes.fromhex(w[2]) if len(w)>2 else b"")
        if w[0]=="out": out=bytes.fromhex(w[2])
    i=np.frombuffer(mem[1],dtype=np.uint32).reshape(-1,8); o=np.frombuffer(out,dtype=np.uint32).reshape(-1,4)
    return i,o
