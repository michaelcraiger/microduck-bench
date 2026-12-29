"""Success and dollars against practice, same x axis.  costplot.py"""
import json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import numpy as np
from cost import KWH, WATTS, minutes
from curves import CACHE, HERE, key
INK, MUTE = "#222", "#666"
by = {}
for s, r in json.loads(CACHE.read_text()).items():
    a, rep, x = key(s); by.setdefault(a, {}).setdefault(rep, {})[x if x <= 8000 else 11000] = 100 * r["success"] / r["n"]


def dollars(a, rep, x):
    if a not in WATTS: return sum(v["cost_usd"] for v in json.load(open(HERE / f"runs/{a}{rep}/log.json"))[:x // 3 + 1])
    return minutes(a, rep, x) / 60 * WATTS[a] / 1000 * KWH


# name, colour, marker, dash, label spots (success, cost)
ARMS = [("claude", "Claude Opus 5.6 writes code", "#2b2b2b", "o", "-", (26, 100, "left"), (26, 1.35, "left")), ("opus-4-8_", "Opus 4.8 writes code", "#2b2b2b", "o", (0, (4, 2)), (21, 37, "left"), (26, 5.2, "left")),
        ("rl_model", "SAC + world model", "#257de0", "^", "-", (560, 62, "right"), (560, .016, "right")), ("rl_twin", "Same SAC, no world model", "#0d9488", "D", "-", (1700, 18, "left"), (90, .0042, "right")), ("ppo", "PPO", "#d9622b", "s", "-", (14500, 74, "left"), (13800, .0078, "left"))]
fig, (A, B) = plt.subplots(2, 1, figsize=(10.5, 9.2), dpi=150, sharex=True)
for a, name, c, mk, ls, la, lb in ARMS:
    runs = by[a]; xs = sorted(set.intersection(*[set(v) for v in runs.values()]))
    for ax, f, lab in ((A, lambda r, x: runs[r][x], la), (B, lambda r, x: dollars(a, r, x), lb)):
        X = [x for x in xs if ax is A or x or a not in WATTS]; M = np.array([[f(r, x) for x in X] for r in sorted(runs)]); m = M.mean(0); at = [x + 1 for x in X]
        if ls == "-": ax.fill_between(at, M.min(0), M.max(0), color=c, alpha=.10, lw=0)
        ax.plot(at, m, color=c, lw=2.4 if ls == "-" else 1.6, ls=ls, marker=mk, ms=5.5 if ls == "-" else 4, mec="white", mew=.8, zorder=3)
        val = f"{m[-1]:.0f}%" if ax is A else f"${m[-1]:.2f}" if m[-1] > .1 else f"${m[-1]:.3f}"
        ax.annotate(f"{name}  {val}", (at[-1], m[-1]), lab[:2], color=INK, fontsize=9.5, ha=lab[2], va="center", zorder=6, arrowprops=dict(arrowstyle="-", color=c, lw=1, shrinkA=2, shrinkB=4))
        if ax is B: assert (np.diff(M, axis=1) >= 0).all(), "a running total fell"; print(name, dict(zip(X, m.round(5))))
for ax in (A, B):
    ax.grid(axis="y", alpha=.25); ax.tick_params(colors=MUTE, labelcolor=INK, labelsize=9)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
A.set_ylim(-3, 106); A.set_yticks(range(0, 101, 20)); A.set_ylabel("Kicks the ball, % of unseen starts"); A.set_title("Success", loc="left", fontsize=12.5)
B.set_yscale("log"); B.set_ylim(1e-5, 12); B.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, .1, 1, 10], ["$0.00001", "$0.0001", "$0.001", "$0.01", "$0.10", "$1", "$10"]); B.set_ylabel("Total $ spent on one run so far (log scale)")
B.set_title("Cost: tokens plus electricity", loc="left", fontsize=12.5)
B.set_xscale("log"); B.set_xticks([1, 4, 11, 16, 101, 1001, 10001], ["0", "3", "10", "15", "100", "1,000", "10,000"]); B.minorticks_off(); B.set_xlim(.88, 34000); B.set_xlabel("Practice attempts so far (log scale)")
fig.text(.012, .01, f"Line: mean of 3 runs; shading: lowest to highest run. Tokens at API list price; electricity from this Mac's own power reading at an assumed ${KWH:.2f} per kWh.\nNot included: hardware, tuning runs, and the work of building the learners and their rewards.", fontsize=8.5, color=MUTE)
fig.tight_layout(rect=(0, .045, 1, 1)); fig.savefig(HERE / "docs/success_and_cost.png")
