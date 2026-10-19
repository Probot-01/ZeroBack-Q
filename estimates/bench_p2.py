import sys, time, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
from zbq.p2 import p2_batched
rng = np.random.default_rng(0)
for N in (256,):
    for C in (1, 116, 1000, 7441, 7441*5, 7441*12, 7441*36):
        x = rng.standard_normal((C, N))
        t=time.perf_counter(); p2_batched(x, 0.999); dt=time.perf_counter()-t
        print(f"N={N} rows={C} {dt:.3f}s  per-step {dt/N*1e3:.3f} ms")
