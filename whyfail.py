"""Replay each older run's last version on 6 unseen starts and record where the attempt gets stuck."""
import multiprocessing as mp, sys, math, collections, glob
from bench import *
from evaluate import load_py
def job(a):
    d, seed = a; f = sorted(glob.glob(f"runs/{d}/ep*.py"))[-1]; tr = []
    global SIM
    try: SIM
    except NameError: SIM = BenchSim(camera=True)
    try: act = load_py(open(f).read())
    except Exception as e: return d, dict(reason=f"code rejected {e!r}"[:90])
    s = episode(SIM, seed, act, trace=tr)
    seen = [o for o, _ in tr if o["ball_forward_m"] is not None]
    dist = [math.hypot(o["ball_forward_m"], o["ball_left_m"]) for o in seen]
    k = [(round(o["ball_forward_m"], 3), round(o["ball_left_m"], 3), a["kick"], round(o["ball_age_s"], 1)) for o, a in tr if a.get("kick") and not o["kicking"] and o["ball_forward_m"] is not None]
    good = lambda f, l, side, _: .055 <= f <= .11 and .015 <= (l if side == "left" else -l) <= .07
    still = sum(1 for _, a in tr if abs(a.get("vx") or 0) < .1 and abs(a.get("wz") or 0) < .3) / max(1, len(tr))
    return d, dict(ok=s["success"], reason=s["reason"], kicks=s["kicks"], good_kicks=sum(good(*x) for x in k), best=s["best_kick_m"], t_found=round(seen[0]["time_s"], 1) if seen else None,
                   closest=round(min(dist), 2) if dist else None, seen=round(sum(o["ball_visible"] for o, _ in tr) / len(tr), 2), idle=round(still, 2), k=k[:4])
if __name__ == "__main__":
    ds = "opus-4-5_1 opus-4-5_2 opus-4-5_3 opus-4-6_3 opus-4-7_1 opus-4-7_3 opus-4-8_1 opus-4-8_2 opus-4-8_3 opus-5_1 opus-5-5_1".split()
    with mp.get_context("spawn").Pool(7) as p: R = p.map(job, [(d, 10_000 + s) for d in ds for s in range(6)], chunksize=3)
    for d in ds:
        print("==", d)
        for x, r in R:
            if x == d: print("  ", r)
