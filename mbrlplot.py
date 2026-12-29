"""Model-based against its model-free twin and PPO, same scorer (see MBRL_PROTOCOL.md).  mbrlplot.py"""
import json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import numpy as np
from curves import CACHE, HERE, key

INK, MUTE = "#222", "#666"
ARMS = [("rl_model", "SAC + world model", "#257de0", "o"), ("rl_twin", "Same SAC, no world model", "#0d9488", "D"), ("ppo", "PPO", "#d9622b", "s")]
XS = [0, 10, 30, 100, 300, 1000, 2000, 4000, 8000, 11000]
by = {}
for s, r in json.loads(CACHE.read_text()).items():
    a, rep, x = key(s); by.setdefault(a, {}).setdefault(rep, {})[x if x <= 8000 else 11000] = r
pct = lambda r: 100 * r["success"] / r["n"]
fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=150); ends = []
for a, name, c, mk in ARMS:
    runs = by[a]; xs = [x for x in XS if all(x in v for v in runs.values())]
    for v in runs.values(): ax.plot([x + 1 for x in xs], [pct(v[x]) for x in xs], color=c, lw=1, alpha=.35, zorder=2)
    m = [np.mean([pct(v[x]) for v in runs.values()]) for x in xs]
    ax.plot([x + 1 for x in xs], m, color=c, lw=2.5, marker=mk, ms=5.5, mec="white", mew=.8, zorder=3); ends.append([m[-1], name, xs[-1] + 1, c])
    print(name, {x: [runs[k][x]["success"] for k in sorted(runs)] for x in xs}, "mean %", [round(v) for v in m])
    f = [v[xs[-1]] for v in runs.values()]
    print("   at", xs[-1], "| median s", [r["median_s"] for r in f], "| fell", [r["fell"] for r in f], "| successes per 100 kicks", [round(100 * r["success"] / max(1, sum(e["kicks"] for e in r["episodes"]))) for r in f])
AT = {"SAC + world model": (820, 60, "right"), "Same SAC, no world model": (1500, 19, "left"), "PPO": (14500, None, "left")}     # clear of the lines
for y, n, x, c in ends:
    tx, ty, ha = AT[n]
    ax.annotate(f"{n}  {y:.0f}%", (x, y), (tx, y if ty is None else ty), color=INK, fontsize=10, va="center", ha=ha, zorder=6, arrowprops=dict(arrowstyle="-", color=c, lw=1.1, shrinkA=2, shrinkB=4))
ax.set_xscale("log"); ax.set_xticks([x + 1 for x in XS if x not in (2000, 4000, 8000, 11000)] + [10001], ["0", "10", "30", "100", "300", "1,000", "10,000"]); ax.minorticks_off(); ax.set_xlim(.88, 45000)
ax.set_ylim(-3, 104); ax.set_yticks(range(0, 101, 20)); ax.grid(axis="y", alpha=.25)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.tick_params(colors=MUTE, labelcolor=INK, labelsize=9)
ax.set_xlabel("Practice attempts so far (log scale)"); ax.set_ylabel("Kicks the ball, % of unseen starts")
ax.set_title("Does a learned world model cut the practice needed?", loc="left", fontsize=12.5)
fig.text(.012, .012, "Thick: mean of 3 runs; thin: each run. Same inputs, actions, reward, training camera and scorer for all.", fontsize=8.5, color=MUTE)
fig.tight_layout(rect=(0, .035, 1, 1)); fig.savefig(HERE / "docs/mbrl_curves.png")
