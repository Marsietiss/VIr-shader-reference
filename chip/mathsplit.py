"""Split mathprobe results by class: normal in -> normal out (error in last places), denormal in, denormal out,
sin/cos range. Run: python -E -P mathsplit.py <denorm mode>"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from mathprobe_inputs import bits, truth, OPS

den = int(sys.argv[1]) if len(sys.argv) > 1 else 3
here = os.path.dirname(os.path.abspath(__file__))
x = bits.view(np.float32).astype(np.float64)
ax = np.abs(x)
TINY = 2.0 ** -126
for op in OPS:
    y = np.load(os.path.join(here, f"math-{op}-d{den}.npy"))[: len(bits)]
    hw = y.view(np.float32).astype(np.float64)
    tr = truth(op, bits.view(np.float32))
    tr32 = tr.astype(np.float32)
    with np.errstate(all="ignore"):
        normal_in = (ax >= TINY) & np.isfinite(x)
        normal_out = np.isfinite(tr) & (np.abs(tr) >= TINY) & (np.abs(tr) < 3.4e38)
        if op in ("v_sin_f32", "v_cos_f32"):
            normal_in &= ax < 256
        m = normal_in & normal_out
        sp = np.spacing(np.abs(tr32[m])).astype(np.float64)
        err = np.abs(hw[m] - tr[m]) / sp
        print(f"== {op} d{den}: normal->normal {m.sum()}: correctly rounded {100 * (y[m] == tr32[m].view(np.uint32)).mean():.2f} %, "
              f"max {err.max():.3f} last places, >0.5: {(err > 0.5).sum()}, >1: {(err > 1).sum()}")
        if (err > 1).any():
            i = np.flatnonzero(m)[np.argmax(err)]
            print(f"     worst: x={x[i]!r} ({bits[i]:08x}) hw={hw[i]!r} ({y[i]:08x}) truth={tr[i]!r}")
        din = (ax > 0) & (ax < TINY)
        if din.any():
            zero_or_inf = np.isinf(hw[din]) | (hw[din] == 0) | np.isnan(hw[din])
            print(f"     denormal in ({din.sum()}): flushed-looking results {zero_or_inf.sum()}; e.g. x={x[din][0]!r} -> {hw[din][0]!r} (truth {tr[din][0]!r})")
        dout = normal_in & np.isfinite(tr) & (np.abs(tr) > 0) & (np.abs(tr) < TINY)
        if dout.any():
            print(f"     denormal truth from normal in ({dout.sum()}): hw zero {(hw[dout] == 0).sum()}, hw denormal {((np.abs(hw[dout]) > 0) & (np.abs(hw[dout]) < TINY)).sum()}; "
                  f"e.g. x={x[dout][0]!r} -> {hw[dout][0]!r} (truth {tr[dout][0]!r})")
        if op in ("v_sin_f32", "v_cos_f32"):
            big = (ax >= 256) & np.isfinite(x)
            same = np.isclose(hw[big], tr[big], atol=1e-3)
            print(f"     |x| >= 256 turns ({big.sum()}): within 1e-3 of the true value {same.sum()}; e.g. x={x[big][0]!r} -> {hw[big][0]!r} (truth {tr[big][0]!r})")
