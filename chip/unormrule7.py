import sys, os, io, contextlib, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collections import Counter
with contextlib.redirect_stdout(io.StringIO()):
    import unormrule as U
def series(Sq, terms):   # Sq/255 at 2^-34 (Sq in 1/2^24 of a texel step... see unormrule): shifted copies, each cut
    v = 0
    for k in range(terms):
        s = 10 - 8 * k
        v += Sq << s if s >= 0 else Sq >> -s
    return v
res = []
for terms in (2, 3, 4, 5):
    for k, tie in ((3, "even"), (3, "up"), (0, "even")):
        for how in ("up", "near"):
            hits = {}
            for g, S, o in U.data: hits[g] = hits.get(g, 0) + (U.to_f32(series(U.q(S, k, tie), terms), 34, how) == o)
            res.append((sum(hits.values()), terms, k, tie, how, hits))
res.sort(key=lambda r: -r[0])
for r in res[:4]: print(r)
best = res[0]
