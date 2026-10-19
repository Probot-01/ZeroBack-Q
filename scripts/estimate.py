# Task 1.14 run-count and compute estimate. Counts from measured split/bin sizes; design multipliers from the plan.
D = {  # B = sum of per-bin test tiles over shift axes, T = test tiles, A = shift axes, nb = bins per axis, V = val-stream tiles, model, size factor vs 512 px forward
 "HRSID":      dict(B=1962, T=1962, A=1, nb=6, V=594,  m="yolo", sf=(800/512)**2),
 "SSDD":       dict(B=232,  T=232,  A=1, nb=4, V=140,  m="yolo", sf=0.7),
 "CloudSEN12": dict(B=904+976, T=975, A=2, nb=4, V=1280, m="unet", sf=1.0),
 "Sen1Floods11": dict(B=78+89, T=90, A=2, nb=4, V=41, m="unet", sf=1.0),
}
SP = {  # SpaceNet secondary validation, inferred sizes (release docs, not yet downloaded)
 "SpaceNet7": dict(B=3800, T=3800, A=1, nb=4, V=0, m="unet", sf=1.0),
 "SpaceNet2": dict(B=6742, T=6742, A=1, nb=3, V=0, m="unet", sf=(650/512)**2),
}
def e3_tiles(d, O):  # one ZBQ config, one seed: per-bin (O orderings + stress) + O mixed + one ramp per axis
    return (O+1)*d["B"] + O*d["T"] + d["A"]*d["T"]
def e4_tiles(d, O):  # step: O seeds x (clean+worst bin); burst: 3 pools x O seeds x base bin
    b = d["T"]/d["nb"]
    return O*2*b + 3*O*b
COST = {  # seconds per ZBQ stream-tile at 512 px: (P2+state part, forward part)
 "A current code, CPU (measured)": {"yolo": (4.35-0.064, 0.064), "unet": (2.01-0.26, 0.26)},
 "B one P2 call per tile, CPU": {"yolo": (0.53, 0.064*1.5), "unet": (0.42, 0.26*1.5)},
 "C P2 on T4, streams batched (inferred)": {"yolo": (0.02, 0.015), "unet": (0.02, 0.03)},
}
def rows(O):
    out = []
    for name, d in D.items():
        e3 = e3_tiles(d, O)*2*2*3            # 2 bit-widths x 2 granularities x 3 seeds
        comp = e3_tiles(d, O)*6*2*1*3        # 6 component variants x 2 bits x 1 gran x 3 seeds
        sweep = e3_tiles(d, O)*16*2*1*1 if name in ("HRSID","CloudSEN12") else 0
        e4 = e4_tiles(d, O)*(1+4)*2*2*1       # main + 4 theta/T0 variants, 2 bits x 2 gran, seed 0
        tune = (O+1)*d["V"]*(1+10)*2*1*1      # 1.12 check + 10 eta/lambda values, val streams
        out.append((name, d, dict(E3=e3, E5comp=comp, E5sweep=sweep, E4=e4, tune=tune)))
    for name, d in SP.items():
        out.append((name, d, dict(E3=e3_tiles(d, O)*2*2*3, E5comp=0, E5sweep=0, E4=0, tune=0)))
    return out
for O in (5, 10):
    print(f"\n==== {O} orderings ====")
    tot = {}
    for name, d, r in rows(O):
        s = sum(r.values())
        print(f"{name:13s} " + " ".join(f"{k}={v/1e3:8.1f}k" for k,v in r.items()) + f"  total={s/1e3:8.1f}k")
        for cn, c in COST.items():
            p2, fw = c[d["m"]]
            tot.setdefault(cn, {}).setdefault("all", 0)
            for k, v in r.items():
                h = v*(p2+fw*d["sf"])/3600
                tot[cn][k] = tot[cn].get(k, 0) + h
                tot[cn]["all"] += h
    for cn, t in tot.items():
        print(f"{cn:42s} " + " ".join(f"{k}={v:9.0f}h" for k,v in t.items()))
