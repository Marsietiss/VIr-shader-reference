"""unary(op, uint32 array) -> uint32 array on gfx1036 (mode 0xC0), in dispatches of 131,072 lanes."""
import os, struct, sys
import numpy as np, igpu
from igpu import Gpu, assemble
BODY = r'''
 s_load_dwordx2 s[10:11], s[0:1], 0x0
 s_load_dwordx2 s[12:13], s[0:1], 0x8
 s_lshl_b32 s2, s2, 8
 v_add_nc_u32_e32 v1, s2, v0
 v_lshlrev_b32_e32 v1, 2, v1
 s_waitcnt lgkmcnt(0)
 global_load_dword v2, v1, s[12:13]
 v_mov_b32_e32 v3, 0
 s_waitcnt vmcnt(0)
 {op}
 global_store_dword v1, v3, s[10:11]
'''
_g=None
def unary(op, x):
    global _g
    if _g is None: _g=Gpu(); assert "Radeon" in _g.name
    g=_g; old=igpu.TEMPLATE
    igpu.TEMPLATE = old.replace(" .amdhsa_user_sgpr_kernarg_segment_ptr 1\n", " .amdhsa_user_sgpr_kernarg_segment_ptr 1\n .amdhsa_system_sgpr_workgroup_id_x 1\n")
    try: c=assemble(BODY.format(op=op if " " in op else op+"_e32 v3, v2"), kargs=16, den32=0, den64=3, clamp=1)
    finally: igpu.TEMPLATE=old
    C=1<<17; r=np.empty(len(x),np.uint32); out=g.alloc(b"\0"*(4*C))
    for s in range(0,len(x),C):
        p=x[s:s+C].astype(np.uint32); n=len(p); p=np.concatenate([p,np.zeros(C-n,np.uint32)])
        i=g.alloc(p.tobytes()); g.run(c,struct.pack("<QQ",out.value,i.value),block=256,grid=C//256)
        r[s:s+n]=np.frombuffer(g.read(out,4*C),np.uint32)[:n]; g.free(i)
    g.free(out); return r
