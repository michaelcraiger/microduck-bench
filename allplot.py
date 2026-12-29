"""Claude writing code against the learners, one scorer.  allplot.py"""
import json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import numpy as np
from curves import CACHE, HERE, key
INK, MUTE = "#222", "#666"
by = {}
for s, r in json.loads(CACHE.read_text()).items():
    a, rep, x = key(s); by.setdefault(a, {}).setdefault(rep, {})[x if x <= 8000 else 11000] = 100 * r["success"] / r["n"]
# name, colour, marker, dash, label position
ARMS = [("claude", "Claude Opus 5.6 writes the code", "#2b2b2b", "o", "-", (26, 100, "left")), ("opus-4-8_", "Opus 4.8 writes the code", "#2b2b2b", "o", (0, (4, 2)), (21, 36, "left")),
        ("rl_model", "SAC + world model", "#257de0", "^", "-", (560, 61, "right")), ("rl_twin", "Same SAC, no world model", "#0d9488", "D", "-", (1700, 19, "left")), ("ppo", "PPO", "#d9622b", "s", "-", (14500, 74, "left"))]
fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=150)
for a, name, c, mk, ls, (tx, ty, ha) in ARMS:
    runs = by[a]; xs = sorted(x for x in set.intersection(*[set(v) for v in runs.values()]) if x != 3732); m = [np.mean([v[x] for v in runs.values()]) for x in xs]
    if ls == "-":
        ax.fill_between([x + 1 for x in xs], [min(v[x] for v in runs.values()) for x in xs], [max(v[x] for v in runs.values()) for x in xs], color=c, alpha=.10, lw=0)
    ax.plot([x + 1 for x in xs], m, color=c, lw=2.5 if ls == "-" else 1.6, ls=ls, marker=mk, ms=5.5 if ls == "-" else 4, mec="white", mew=.8, zorder=3)
    at = -1
    ax.annotate(f"{name}  {m[-1]:.0f}%", (xs[at] + 1, m[at]), (tx, ty), color=INK, fontsize=9.5, ha=ha, va="center", zorder=6, arrowprops=dict(arrowstyle="-", color=c, lw=1, shrinkA=2, shrinkB=4))
    print(name, dict(zip(xs, [round(v) for v in m])))
ax.set_xscale("log"); ax.set_xticks([1, 4, 11, 16, 101, 1001, 10001], ["0", "3", "10", "15", "100", "1,000", "10,000"]); ax.minorticks_off(); ax.set_xlim(.88, 34000)
ax.set_ylim(-3, 106); ax.set_yticks(range(0, 101, 20)); ax.grid(axis="y", alpha=.25)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.tick_params(colors=MUTE, labelcolor=INK, labelsize=9)
ax.set_xlabel("Practice attempts so far (log scale)"); ax.set_ylabel("Kicks the ball, % of unseen starts")
ax.set_title("Find the ball and kick it: writing code against learning by trial", loc="left", fontsize=12.5)
fig.text(.012, .012, "Line: mean of 3 runs; shading: lowest to highest run. Claude was told roughly where a kick works and can use memory; the learners start from nothing.", fontsize=8.5, color=MUTE)
fig.tight_layout(rect=(0, .035, 1, 1)); fig.savefig(HERE / "docs/all_approaches.png")
