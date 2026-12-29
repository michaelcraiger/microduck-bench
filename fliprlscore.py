"""Score flip learners' saved versions on the unseen starts.  fliprlscore.py <out.json> <first start> <n> <file.pt or .py>..."""
import json, sys, multiprocessing as mp
from flip import FlipSim, episode
from fliprl import H, load_act
from evaluate import load_py
_s = None
def job(j):
    global _s
    _s = _s or FlipSim(H); return j[0], episode(_s, j[1], load_py(open(j[0]).read()) if j[0].endswith(".py") else load_act(j[0], seed=j[1]))      # fresh action noise per start, as in training
if __name__ == "__main__":
    out, a, n, ps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]; R = {p: [] for p in ps}
    with mp.get_context("spawn").Pool(14) as pool:
        for p, r in pool.imap_unordered(job, [(p, k) for p in ps for k in range(a, a + n)]): R[p].append(r)
    for p in ps: v = R[p]; f = lambda k: sum(bool(x[k]) for x in v); print(p[-40:], "success", f("success"), "clean", f("clean"), "inverted", sum(x["airborne_inverted"] and not x["bad_inversion"] for x in v), "feet first", sum(x["first_touch"] == ["foot"] for x in v), "peak g", sorted(x["peak_g"] for x in v)[n // 2])
    json.dump(R, open(out, "w"))
