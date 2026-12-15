import numpy as np
from mathprobe import SPECIAL, truth, OPS
k = np.arange(1 << 20, dtype=np.uint64)
bits = np.concatenate([np.array(SPECIAL, dtype=np.uint32), ((k << 12) | ((k * 2654435761) & 0xfff)).astype(np.uint32)])
