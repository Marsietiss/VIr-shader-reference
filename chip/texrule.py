import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import texprobe as T
W, H = 64, 4
tex = np.tile(np.arange(W, dtype=np.float32), H).tobytes()
# bilinear: fraction f past centre 10 in 1/8192 texel steps over [0, 3/256]
fs = [s / 8192.0 for s in range(0, 97)]
r = T.run("rule-bil", T.SAMPLE, tex, W, H, 22, [((10.5 + f) / W, 0.5 / H) for f in fs], case=False)
w = r[:len(fs), 0].view(np.float32) - 10.0
prev = None
for f, x in zip(fs, w):
    if x != prev:
        print(f"bilinear: from f = {f*256:.4f}/256 texel the weight is {x*256:.4f}/256"); prev = x
# point: offsets below edge 11/64 in texel fractions
for d in (1/64, 1/128, 1/256, 1/512 + 1/8192, 1/512, 1/512 - 1/8192, 1/1024, 0.0):
    rr = T.run("rule-pt", T.SAMPLE, tex, W, H, 22, [((11 - d) / W, 0.5 / H), ((11 + d) / W, 0.5/H)], linear=False, case=False)
    print(f"point: edge 11 minus {d*256:.3f}/256 texel -> texel {int(rr[0,0].view(np.float32))}; plus -> {int(rr[1,0].view(np.float32))}")
