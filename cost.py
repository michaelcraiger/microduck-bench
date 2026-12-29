"""Dollars per run at each practice count: tokens at list price plus this Mac's electricity.  cost.py"""
import json
from statistics import mean
KWH = 0.30                                    # assumed $ per kWh
WATTS = dict(ppo=25, rl_model=34, rl_twin=26) # one run alone: 9 W idle + its share of the extra draw (one or two readings each)
def llm(name):
    for n, a in ((0, 0), (1, 3), (3, 9), (5, 15)): yield a, mean(sum(x["cost_usd"] for x in json.load(open(f"runs/{name}{i}/log.json"))[:n + 1]) for i in (1, 2, 3))
def minutes(name, i, a):
    """Training time up to attempt a. A run resumed later restarts its clock, so add the sittings up."""
    best, base, prev = None, 0.0, 0.0
    for l in open(f"runs/{name}{i}/log.jsonl"):
        r = json.loads(l)
        if r["min"] < prev: base += prev
        prev = r["min"]
        if best is None or abs(r["episodes"] - a) < best[0]: best = abs(r["episodes"] - a), base + r["min"]
    return best[1]
def rl(name, at):
    for a in at: yield a, mean(minutes(name, i, a) for i in (1, 2, 3)) / 60 * WATTS[name] / 1000 * KWH
if __name__ == "__main__":
    for n in ("claude", "opus-4-8_"): print(n, {a: f"${d:.2f}" for a, d in llm(n)})
    for n, at in (("rl_model", (100, 300, 1000)), ("rl_twin", (100, 300, 1000)), ("ppo", (100, 300, 1000, 11000))): print(n, {a: f"${d:.4f}" for a, d in rl(n, at)}, "| ceiling at 100 W:", {a: f"${d * 100 / WATTS[n]:.3f}" for a, d in rl(n, at[-1:])})
