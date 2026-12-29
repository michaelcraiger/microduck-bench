"""Final PPO policies: geometric (training) camera vs the rendered (scoring) one."""
import glob, multiprocessing as mp, sys
from bench import *
from ppo import load_controller
def job(a):
    p, seed = a; global S
    if "S" not in globals(): S = BenchSim(camera=False)
    return p, episode(S, seed, load_controller(p))["success"]
if __name__ == "__main__":
    ps = [max(glob.glob(f"runs/ppo{r}/final*.pt")) for r in (1, 2, 3)]
    with mp.get_context("spawn").Pool(6) as pool: R = pool.map(job, [(p, s) for p in ps for s in EVAL_SEEDS])
    for p in ps: print(p, "training camera, same 30 starts:", sum(ok for q, ok in R if q == p), "/ 30")
