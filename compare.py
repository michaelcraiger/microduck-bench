"""Every Opus version and PPO on the kick task: learning curves, then the metrics all of them share.  compare.py"""
import json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import numpy as np
from curves import CACHE, HERE, key

INK, MUTE, PPO = "#222", "#666", "#d9622b"
RAMP = ["#5cc4a0", "#25a57d", "#0b7f5b", "#00563c", "#84b9f3", "#257de0", "#0e3d7e"]     # 4.x green, 5.x blue; darker = newer
by = {}
for s, r in json.loads(CACHE.read_text()).items():
    a, rep, x = key(s)
    n = "PPO" if a == "ppo" else "Opus 5.6" if a == "claude" else "Opus " + a[5:-1].replace("-", ".") if a.startswith("opus-") else None
    if n: by.setdefault(n, {}).setdefault(rep, {})[x] = r
opus = sorted((n for n in by if n != "PPO"), key=lambda n: [int(v) for v in n[5:].split(".")])
col = dict(zip(opus, RAMP), PPO=PPO)
pct = lambda r: 100 * r["success"] / r["n"]


def clean(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTE, labelcolor=INK, labelsize=9)


def curves():
    fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=150); ends = []
    for n in opus:
        runs = by[n]; xs = sorted(set.intersection(*[set(v) for v in runs.values()]))
        ys = [np.mean([pct(v[x]) for v in runs.values()]) for x in xs]
        ax.plot([x + 1 for x in xs], ys, color=col[n], lw=2.2, marker="o", ms=5, mec="white", mew=.8, zorder=3)
        if xs[-1] < 15: ax.plot(xs[-1] + 1, ys[-1], "x", color=INK, ms=8, mew=1.8, zorder=5)
        full = [v for v in runs.values() if 15 in v]
        # 4.6 / 4.7 lost runs to my limits: past the common point, dashed = the runs that finished
        if xs[-1] < 15 and full:
            xd = [x for x in sorted(full[0]) if x >= xs[-1]]; yd = [ys[-1]] + [np.mean([pct(v[x]) for v in full]) for x in xd[1:]]
            ax.plot([x + 1 for x in xd], yd, color=col[n], lw=1.8, ls=(0, (4, 2)), marker="o", ms=4, mec="white", mew=.8, zorder=3); ys = yd; xs = xd
        ends.append([ys[-1], n + ("*" if len(full) < 3 else ""), xs[-1] + 1, col[n]])
    ends.sort(); lab = [e[0] for e in ends]                       # spread the end labels so none touch
    for _ in range(500):
        for i in range(len(lab) - 1):
            d = 4.6 - (lab[i + 1] - lab[i])
            if d > 0: lab[i] -= d / 2; lab[i + 1] += d / 2
        lab = [min(max(y, 3), 101) for y in lab]
    for (y, n, x, c), ly in zip(ends, lab):
        ax.annotate(f"{n}  {y:.0f}%", (x, y), (24, ly), color=INK, fontsize=9.5, va="center", zorder=6, bbox=dict(fc="white", ec="none", pad=.8, alpha=.9),
                    arrowprops=dict(arrowstyle="-", color=c, lw=1.1, shrinkA=0, shrinkB=3))
    runs = [{(x if x <= 8000 else 11000): pct(r) for x, r in v.items()} for v in by["PPO"].values()]
    xs = sorted(set.intersection(*[set(v) for v in runs])); ys = [np.mean([v[x] for v in runs]) for x in xs]
    ax.plot([x + 1 for x in xs], ys, color=PPO, lw=2.4, marker="s", ms=4.5, mec="white", mew=.8, zorder=3)
    ax.annotate(f"PPO  {ys[-1]:.0f}%", (xs[-1] + 1, ys[-1]), (0, 11), textcoords="offset points", ha="center", fontsize=10, color=INK)
    ax.set_xscale("log"); ax.set_xticks([1, 4, 7, 11, 16, 101, 1001, 10001], ["0", "3", "6", "10", "15", "100", "1,000", "10,000"]); ax.minorticks_off()
    ax.set_xlim(.88, 17000); ax.set_ylim(-3, 106); ax.set_yticks(range(0, 101, 20)); ax.grid(axis="y", alpha=.25); clean(ax)
    ax.set_xlabel("Practice attempts so far (log scale)"); ax.set_ylabel("Kicks the ball, % of 30 unseen starts")
    ax.set_title("Find the ball and kick it: every Opus version and PPO", loc="left", fontsize=12.5)
    fig.text(.012, .012, "Green 4.x, blue 5.x, darker = newer. Mean of 3 runs each.  * Runs cut off by time or cost limits: x is the last point all 3 reached\n(Opus 4.6 stops there); dashed is the 2 runs of 4.7 that finished.", fontsize=8.5, color=MUTE)
    fig.tight_layout(rect=(0, .055, 1, 1)); fig.savefig(HERE / "docs/learning_curves_all.png")


def metrics():
    names = opus + ["PPO"]
    last = {n: [v[max(v)] for v in by[n].values()] for n in names}; early = {n: sum(max(v) < 15 for v in by[n].values()) for n in opus}; early["PPO"] = 0
    kicks = lambda r: sum(e["kicks"] for e in r["episodes"])
    pan = [("Success", "% of 30 unseen starts", lambda r: pct(r), (0, 105)),
           ("Time to a successful kick", "median seconds, successes only", lambda r: r["median_s"] if r["success"] >= 3 else None, (0, 62)),
           ("Kick accuracy", "successes per 100 kicks tried", lambda r: 100 * r["success"] / kicks(r) if kicks(r) >= 10 else None, (0, 105))]
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 4.6), dpi=150, sharey=True)
    for ax, (ti, sub, f, lim) in zip(axs, pan):
        print(ti)
        for i, n in enumerate(names):
            v = [f(r) for r in last[n]]; ok = [x for x in v if x is not None]; print("  ", n, [None if x is None else round(x, 1) for x in v])
            if not ok: ax.text(lim[1] * .02, i, "too few to say", fontsize=8.5, color=MUTE, va="center"); continue
            m = np.mean(ok); ax.plot([0, m], [i, i], color=col[n], lw=2, alpha=.45, zorder=1)
            ax.scatter(ok, [i] * len(ok), s=20, color="white", edgecolor=MUTE, lw=1, zorder=3); ax.scatter([m], [i], s=75, color=col[n], edgecolor="white", lw=1.2, zorder=2)
            ax.text(max(ok) + lim[1] * .035, i, f"{m:.0f}", va="center", fontsize=9.5, color=INK)
        ax.set_xlim(0, lim[1] * 1.1); ax.set_title(ti, loc="left", fontsize=11.5, pad=20); ax.text(0, 1.025, sub, transform=ax.transAxes, fontsize=9, color=MUTE)
        ax.grid(axis="x", alpha=.25); clean(ax)
    axs[0].set_yticks(range(len(names)), [n + ("*" if early[n] else "") for n in names]); axs[0].invert_yaxis()
    fig.text(.012, .012, "Final version of each run. Filled: mean; hollow: each run. Practice: 15 attempts for Opus, about 11,000 for PPO.  * some runs stopped early (all 3 of 4.6, one of 4.7).", fontsize=8.5, color=MUTE)
    fig.tight_layout(rect=(0, .045, 1, 1)); fig.savefig(HERE / "docs/kick_metrics.png")


curves(); metrics()
