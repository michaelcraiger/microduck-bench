"""Score every saved version on the held-out starts (cached), then plot.
    curves.py score [procs] | curves.py plot
"""
import json, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent; CACHE = HERE / "runs/results.json"


def specs():
    out = ["soccer"]
    for d in sorted([*(HERE / "runs").glob("claude*"), *(HERE / "runs").glob("opus*")]):
        out += [f"py:{p}" for p in sorted(d.glob("ep*.py"))]
    for d in sorted((HERE / "runs").glob("*ppo*")):
        ck = sorted(d.glob("*ep*.pt"), key=lambda p: int(p.stem[-6:]))
        out += [f"ppo:{p}" for p in (ck[-1:] if d.name.startswith("first") else ck)]   # abandoned batch: last one only
    for d in sorted((HERE / "runs").glob("rl_*")):
        out += [f"rl:{p}" for p in sorted(d.glob("ep*.pt"))]
    return out


def key(s):
    m = re.search(r"runs/(claude|ppo|firstppo|opus-[\d-]+_|rl_model|rl_twin)(\d+)/(?:final_)?ep(\d+)", s)
    return (m[1], int(m[2]), int(m[3])) if m else ("soccer", 0, 0)


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def score(procs):
    from evaluate import evaluate, summary
    done = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo = [s for s in specs() if s not in done]
    for i in range(0, len(todo), 4):
        for s, rs in evaluate(todo[i:i + 4], procs=procs).items():
            done[s] = dict(summary(rs), episodes=rs)
            print(key(s), {k: v for k, v in done[s].items() if k != "episodes"}, flush=True)
        CACHE.write_text(json.dumps(done))


def plot():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    res = json.loads(CACHE.read_text()); by = {}
    for s, r in res.items():
        a, rep, x = key(s); by.setdefault(a, {}).setdefault(rep, []).append((x, 100 * r["success"] / r["n"]))
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    for a, col, lab in (("claude", "#C4552D", "Claude writes the controller"), ("ppo", "#2D6CC4", "PPO")):
        curves = {k: sorted(v) for k, v in by.get(a, {}).items()}
        for v in curves.values():
            ax.plot([x + 1 for x, _ in v], [y for _, y in v], color=col, alpha=.3, lw=1, marker="o", ms=2.5)
        # each run's last checkpoint falls at its own count (~11,000): average those together
        curves = {k: [(x if x <= 8000 else 11000, y) for x, y in v] for k, v in curves.items()}
        xs = sorted(set.intersection(*[{x for x, _ in v} for v in curves.values()])) if curves else []
        ax.plot([x + 1 for x in xs], [np.mean([dict(v)[x] for v in curves.values()]) for x in xs], color=col, lw=2.6, marker="o", ms=5, label=f"{lab} (mean of {len(curves)} runs)")
    if "soccer" in res:
        ax.axhline(100 * res["soccer"]["success"] / res["soccer"]["n"], color="#777", ls="--", lw=1.4, label="Tool's hand-written soccer program")
    ax.set_xscale("log"); ax.set_xticks([1, 4, 11, 101, 1001, 10001], ["0", "3", "10", "100", "1,000", "10,000"]); ax.minorticks_off()
    ax.set_ylim(-3, 103); ax.set_xlabel("Practice attempts so far (log scale)"); ax.set_ylabel("Kicks the ball, % of 30 unseen starts")
    ax.set_title("Find the ball and kick it: success against practice", loc="left", fontsize=12)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=.25); ax.legend(frameon=False, loc="center", bbox_to_anchor=(.5, .62)); fig.tight_layout(); fig.savefig(HERE / "docs/learning_curves.png")


def generations():
    """One panel per Opus version: thin = each run, bold = mean over the runs that got that far."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    by = {}
    for s, r in json.loads(CACHE.read_text()).items():
        a, rep, x = key(s)
        if a == "claude": a = "opus-5-6_"
        if a.startswith("opus-"): by.setdefault(a[5:-1].replace("-", "."), {}).setdefault(rep, {})[x] = r["success"]
    names = sorted(by, key=lambda v: [int(n) for n in v.split(".")])
    fig, axs = plt.subplots(1, len(names), figsize=(12.5, 3.6), dpi=150, sharey=True)
    for ax, n in zip(axs, names):
        runs = by[n]; xs = sorted({x for v in runs.values() for x in v})
        for v in runs.values():
            ax.plot(sorted(v), [v[x] for x in sorted(v)], color="#8a8a86", lw=1, marker="o", ms=2.5)
            if max(v) < 15: ax.plot(max(v), v[max(v)], marker="x", ms=7, mew=1.8, color="#333")
        full = [x for x in xs if all(x in v for v in runs.values())]
        mean = [np.mean([v[x] for v in runs.values()]) for x in full]
        ax.plot(full, mean, color="#2a78d6", lw=2.4, marker="o", ms=5)
        ax.set_title(f"Opus {n}", fontsize=11, loc="left"); ax.set_xticks([0, 5, 10, 15]); ax.set_xlim(-1, 16); ax.set_ylim(-1.5, 31.5); ax.set_yticks([0, 10, 20, 30])
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.grid(axis="y", alpha=.25); ax.tick_params(labelsize=9)
        print(n, {x: [runs[k].get(x) for k in sorted(runs)] for x in xs})
    axs[0].set_ylabel("Balls kicked, out of 30 unseen starts")
    fig.supxlabel("Practice attempts so far", fontsize=10, y=.07)
    fig.text(.012, .012, "Blue: mean of 3 runs, while all 3 were still going.  Grey: each run.  x: run stopped early (time or cost limit).", fontsize=9, color="#555")
    fig.tight_layout(rect=(0, .06, 1, 1)); fig.savefig(HERE / "docs/opus_generations.png")


if __name__ == "__main__":
    if sys.argv[1] == "generations": sys.exit(generations())
    score(int(sys.argv[2]) if len(sys.argv) > 2 else 5) if sys.argv[1] == "score" else plot()
