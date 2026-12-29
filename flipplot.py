"""Backflip: landings, clean landings and dollars against practice.  flipplot.py"""
import json, re
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import numpy as np
from cost import KWH, WATTS
from curves import HERE
INK, MUTE, DONE = "#222", "#666", 11000
by = {}
for f in ("flip_all_scores.json", "flip_more_scores.json"):
    if (HERE / "runs" / f).exists():
        for p, v in json.loads((HERE / "runs" / f).read_text()).items():
            if "/ep010000" in p: continue                                       # the final version, ~11,000, stands for the end of a PPO run
            if m := re.search(r"fr_(model|twin1|twin|ppo)(\d)/(final_)?ep(\d+)", p):
                if m[3] and m[1] != "ppo": continue
                a, rep, x = m[1], int(m[2]), DONE if m[3] else int(m[4])
            else: m = re.search(r"flip080_(\d)/v(\d+)", p); a, rep, x = "claude", int(m[1]), 3 * int(m[2])
            by.setdefault(a, {}).setdefault(rep, {})[x] = (100 * np.mean([r["success"] for r in v]), 100 * np.mean([r["clean"] for r in v]))


def dollars(a, rep, x):
    if a == "claude": return sum(r["cost_usd"] for r in json.load(open(HERE / f"runs/flip080_{rep}/log.json"))[:x // 3 + 1])
    L = [json.loads(l) for l in open(HERE / f"runs/fr_{a}{rep}/log.jsonl")]
    return min(L, key=lambda r: abs(r["episodes"] - x))["min"] / 60 * WATTS[dict(model="rl_model", ppo="ppo").get(a, "rl_twin")] / 1000 * KWH


ARMS = [("claude", "Claude Opus 5.6 writes code", "#2b2b2b", "o", "-"), ("ppo", "PPO", "#d9622b", "s", "-"), ("model", "SAC + world model", "#257de0", "^", "-"),
        ("twin", "SAC, no world model (its best setting)", "#0d9488", "D", "-"), ("twin1", "SAC, no world model (same setting)", "#0d9488", "D", (0, (3, 2)))]
if __name__ == "__main__":
    fig, axs = plt.subplots(3, 1, figsize=(10.5, 11.5), dpi=150, sharex=True)
    for a, name, c, mk, ls in ARMS:
        runs = by[a]; xs = sorted(set.intersection(*[set(v) for v in runs.values()]))
        print(name, "runs", len(runs))
        for i, ax in enumerate(axs):
            X = [x for x in xs if i < 2 or x >= 100 or a == "claude"]     # the learners log time every 25 attempts: too coarse before 100
            M = np.array([[runs[r][x][i] if i < 2 else dollars(a, r, x) for x in X] for r in sorted(runs)]); m = M.mean(0); at = [x + 1 for x in X]
            if i == 2: assert (np.diff(M, axis=1) >= 0).all(), "a running total fell"
            if ls == "-": ax.fill_between(at, M.min(0), M.max(0), color=c, alpha=.10, lw=0)
            ax.plot(at, m, color=c, lw=2.4 if ls == "-" else 1.6, ls=ls, marker=mk, ms=5.5 if ls == "-" else 4, mec="white", mew=.8, zorder=3, label=f"{name}, {len(runs)} runs")
            print("  ", ("landed", "clean", "$")[i], {x: (round(float(v), 4 if i == 2 else 1), [round(float(q), 4 if i == 2 else 0) for q in M[:, j]]) for j, (x, v) in enumerate(zip(X, m))})
    for ax, t, y in zip(axs, ("Lands the backflip", "Lands it cleanly: nothing but the feet touches the mat", "Cost: tokens plus electricity"), ("% of 90 unseen starts", "% of 90 unseen starts", "Total $ for one run (log scale)")):
        ax.set_title(t, loc="left", fontsize=12.5); ax.set_ylabel(y); ax.grid(axis="y", alpha=.25); ax.tick_params(colors=MUTE, labelcolor=INK, labelsize=9)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    for ax in axs[:2]: ax.set_ylim(-3, 104); ax.set_yticks(range(0, 101, 20))
    axs[0].legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(.36, 1.04))
    b = axs[2]; b.set_yscale("log"); b.set_ylim(1e-5, 12); b.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, .1, 1, 10], ["$0.00001", "$0.0001", "$0.001", "$0.01", "$0.10", "$1", "$10"])
    b.set_xscale("log"); b.set_xticks([1, 4, 11, 22, 101, 1001, 10001], ["0", "3", "10", "21", "100", "1,000", "10,000"]); b.minorticks_off(); b.set_xlim(.88, 16000); b.set_xlabel("Practice attempts so far (log scale)")
    fig.text(.012, .008, f"Line: mean over runs; shading: lowest to highest run. Tokens at API list price; electricity from this Mac's power reading at an assumed ${KWH:.2f} per kWh.\nNot included: hardware, tuning runs, and the work of building the learners and their rewards.", fontsize=8.5, color=MUTE)
    fig.tight_layout(rect=(0, .035, 1, 1)); fig.savefig(HERE / "docs/flip_success_and_cost.png")
