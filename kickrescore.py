"""Rescore every kick learner with its own action noise per start and repeat.  kickrescore.py [limit]"""
import json, sys, time, multiprocessing as mp
import evaluate as ev
from bench import EVAL_SEEDS, BenchSim, episode
from curves import HERE, key, specs
OUT = HERE / "runs/kick_rescore.json"; _s = None


def job(j):
    global _s
    spec, seed, rep = j; _s = _s or BenchSim(camera=True)
    return spec, rep, episode(_s, seed, rep=rep, **ev.make(spec, seed + 100_000 * rep))


if __name__ == "__main__":
    todo = [s for s in specs() if key(s)[0] in ("ppo", "rl_model", "rl_twin") and key(s)[2] >= 100 and not 3000 < key(s)[2] < 4000]
    if len(sys.argv) > 1: todo = [s for s in todo if key(s)[2] >= 1000][:int(sys.argv[1])]
    jobs = [(s, k, r) for r in range(2) for s in todo for k in EVAL_SEEDS]
    R, t = {}, time.time()
    with mp.get_context("spawn").Pool(9) as pool:
        for i, (s, rep, r) in enumerate(pool.imap_unordered(job, jobs), 1):
            R.setdefault(s, []).append(dict(r, rep=rep))
            if i % 100 == 0 or i == len(jobs): print(i, len(jobs), round(time.time() - t), "s", flush=True); OUT.write_text(json.dumps(R))
    for s in todo: print(key(s), sum(r["success"] for r in R[s]), "/", len(R[s]))
