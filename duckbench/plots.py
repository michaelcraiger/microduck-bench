"""Charts from the saved scores. Needs only runs/, matplotlib and numpy."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from duckbench.paths import DOCS
from duckbench.results import DOLLARS_PER_KWH, by_run, dollars, load_scores, shared_points
from duckbench.tasks import get_task

INK, MUTED = "#222", "#666"
STYLE = {  # arm: label, colour, marker
    "claude-opus-5-6": ("Claude Opus 5.6 writes code", "#2b2b2b", "o"),
    "ppo": ("PPO", "#d9622b", "s"),
    "sac-model": ("SAC + world model", "#257de0", "^"),
    "sac": ("SAC, no world model", "#0d9488", "D"),
    "sac-1-update": ("SAC, no world model, world-model settings", "#7cc7bf", "v"),
    "hand-written": ("Hand-written program", "#888888", "o"),
}
MODELS = {
    "claude-opus-4-5": "#5cc4a0",
    "claude-opus-4-6": "#25a57d",
    "claude-opus-4-7": "#0b7f5b",
    "claude-opus-4-8": "#00563c",
    "claude-opus-5": "#84b9f3",
    "claude-opus-5-5": "#257de0",
    "claude-opus-5-6": "#0e3d7e",
}
COUNTS = [0, 3, 10, 30, 100, 1000, 10000]


def model_name(arm):
    return "Opus " + arm.removeprefix("claude-opus-").replace("-", ".")


def styles(arms):
    """Several versions of one model are told apart by shade and named by version."""
    several = sum(arm in MODELS for arm in arms) > 1
    return {arm: (model_name(arm), MODELS[arm], "o") if several and arm in MODELS else STYLE[arm] for arm in arms}


def tidy(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9)
    ax.grid(axis=grid, alpha=0.25)


def finish(fig, name, note):
    fig.text(0.012, 0.012, note, fontsize=8.5, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.045 + 0.02 * note.count("\n"), 1, 1))
    fig.savefig(DOCS / name)
    plt.close(fig)


def curve(runs, value):
    """(attempts, values: run x point) over the points every run reached, where `value` is known for all of them."""
    points = [(x, [value(v) for v in versions]) for x, versions in shared_points(runs)]
    points = [(x, ys) for x, ys in points if None not in ys]
    return [x for x, _ in points], np.array([ys for _, ys in points]).T


def continuation(runs, value, start):
    """Mean of the runs that went on after others were cut off. One run is not a mean."""
    furthest = max(max(run) for run in runs.values())
    longest = [run for run in runs.values() if max(run) == furthest]
    if len(longest) < 2:
        return [], []
    xs = [x for x in sorted(longest[0]) if x > start and all(x in run for run in longest)]
    return xs, [np.mean([value(run[x]) for run in longest]) for x in xs]


def learning_curves(task_name, arms, out, metrics=1, cost=False, every_run=False, baseline=None, note=""):
    """Practice attempts against each metric, and optionally against dollars."""
    task, scores = get_task(task_name), load_scores(task_name)
    runs, look = by_run(scores), styles(arms)
    shaded = not every_run and len(arms) < 7  # more would be a blur
    panels = [(m.title, m.unit, lambda v, m=m: m.value(scores[v])) for m in task.metrics[:metrics]]
    if cost:
        panels.append(("Cost: tokens plus electricity", "total $ for one run (log scale)", dollars))
    fig, axes = plt.subplots(len(panels), 1, figsize=(10.5, 1 + 4.2 * len(panels)), dpi=150, sharex=True, squeeze=False)
    for ax, (title, unit, value) in zip(axes[:, 0], panels):
        money, ends = value is dollars, []
        for arm in arms:
            label, colour, marker = look[arm]
            xs, ys = curve(runs[arm], (lambda v: value(v) or None) if money else value)
            at, mean = [x + 1 for x in xs], ys.mean(0)
            if every_run:
                ax.plot(at, ys.T, color=colour, lw=1, alpha=0.35)
            elif shaded:
                ax.fill_between(at, ys.min(0), ys.max(0), color=colour, alpha=0.10, lw=0)
            (line,) = ax.plot(at, mean, color=colour, lw=2.4, marker=marker, ms=5.5, mec="white", mew=0.8, zorder=3)
            end = mean[-1]
            more, tail = continuation(runs[arm], value, xs[-1]) if arm.startswith("claude-") else ([], [])
            if more:
                ax.plot([at[-1], *(x + 1 for x in more)], [end, *tail], color=colour, lw=1.6, ls=(0, (4, 2)))
                end = tail[-1]
            ends.append(
                (end, line, f"{label}  " + (f"${end:.2g}" if money and end < 0.1 else f"${end:.2f}" if money else f"{end:.0f}%"))
            )
        if baseline and not money:
            level = value(next(iter(runs[baseline][1].values())))
            line = ax.axhline(level, color=STYLE[baseline][1], ls="--", lw=1.4)
            ends.append((level, line, f"{STYLE[baseline][0]}  {level:.0f}%"))
        ends.sort(key=lambda e: -e[0])
        ax.legend(
            [e[1] for e in ends],
            [e[2] for e in ends],
            frameon=False,
            fontsize=9.5,
            loc="center left",
            bbox_to_anchor=(1.0, 0.5),
            title="After the last practice shown",
            title_fontsize=8.5,
            alignment="left",
        )
        ax.set_title(title, loc="left", fontsize=12.5)
        ax.set_ylabel(unit)
        if money:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(lambda y, _: "$" + (f"{y:g}" if y >= 1 else f"{y:.5f}".rstrip("0")))
        else:
            ax.set_ylim(-3, 106)
        tidy(ax)
    ax.set_xscale("log")
    ax.set_xticks([n + 1 for n in COUNTS], [f"{n:,}" for n in COUNTS])
    ax.minorticks_off()
    ax.set_xlabel("Practice attempts so far (log scale)")
    spread = "; thin: each run" if every_run else "; shading: lowest to highest run" if shaded else ""
    lines = f"Line: mean of all runs{spread}. {note}".strip()
    if cost:
        lines += (
            f"\nTokens at API list price; electricity from this Mac's power reading at an assumed ${DOLLARS_PER_KWH:.2f} per kWh. "
            "Left out: hardware, tuning runs, building the learners."
        )
    finish(fig, out, lines)


def one_panel_each(task_name, arms, out):
    """Every run of every arm, side by side."""
    task, scores = get_task(task_name), load_scores(task_name)
    runs = by_run(scores)
    fig, axes = plt.subplots(1, len(arms), figsize=(1.8 * len(arms), 3.6), dpi=150, sharex=True, sharey=True)
    furthest = max(max(run) for arm in arms for run in runs[arm].values())
    for ax, arm in zip(axes, arms):
        for run in runs[arm].values():
            ys = [task.metrics[0].value(scores[run[x]]) for x in sorted(run)]
            ax.plot(sorted(run), ys, color="#8a8a86", lw=1, marker="o", ms=2.5)
            if max(run) < furthest:
                ax.plot(max(run), ys[-1], marker="x", ms=7, mew=1.8, color="#333")
        xs, ys = curve(runs[arm], lambda v: task.metrics[0].value(scores[v]))
        ax.plot(xs, ys.mean(0), color="#2a78d6", lw=2.4, marker="o", ms=5)
        ax.set_title(model_name(arm) if arm.startswith("claude-") else STYLE[arm][0], loc="left", fontsize=11)
        ax.set_ylim(-4, 105)
        tidy(ax)
    axes[0].set_ylabel(task.metrics[0].unit)
    fig.supxlabel("Practice attempts so far", fontsize=10, y=0.08)
    finish(fig, out, "Blue: mean, while every run was still going.  Grey: each run.  x: run stopped early (time or cost limit).")


def final_metrics(task_name, arms, out):
    """How good each finished controller is, on every metric of the task."""
    task, scores = get_task(task_name), load_scores(task_name)
    runs, look = by_run(scores), styles(arms)
    fig, axes = plt.subplots(1, len(task.metrics), figsize=(4.2 * len(task.metrics), 1 + 0.45 * len(arms)), dpi=150, sharey=True)
    for ax, metric in zip(axes, task.metrics):
        for i, arm in enumerate(arms):
            values = [metric.value(scores[run[max(run)]]) for run in runs[arm].values()]
            values = [v for v in values if v is not None]
            if not values:
                ax.text(metric.limits[1] * 0.02, i, "too few to say", fontsize=8.5, color=MUTED, va="center")
                continue
            mean, colour = np.mean(values), look[arm][1]
            ax.plot([0, mean], [i, i], color=colour, lw=2, alpha=0.45, zorder=1)
            ax.scatter([mean], [i], s=75, color=colour, edgecolor="white", lw=1.2, zorder=2)
            ax.scatter(values, [i] * len(values), s=20, color="white", edgecolor=MUTED, lw=1, zorder=3)
            ax.text(max(values) + metric.limits[1] * 0.035, i, f"{mean:.0f}", va="center", fontsize=9.5, color=INK)
        ax.set_xlim(0, metric.limits[1] * 1.1)
        ax.set_title(metric.title, loc="left", fontsize=11.5, pad=20)
        ax.text(0, 1.025, metric.unit, transform=ax.transAxes, fontsize=9, color=MUTED)
        tidy(ax, "x")
    axes[0].set_yticks(range(len(arms)), [look[arm][0] for arm in arms])
    axes[0].invert_yaxis()
    finish(fig, out, "Last version of each run. Filled: mean; hollow: each run.")


def draw_all():
    """Every chart in docs/."""
    opus = list(MODELS)
    newest = opus[-1]
    head_start = "Claude was told roughly where a kick works; the learners start from nothing."
    learning_curves("kick", [newest, "sac-model", "sac", "ppo"], "success_and_cost.png", cost=True, note=head_start)
    learning_curves("kick", [newest, "claude-opus-4-8", "sac-model", "sac", "ppo"], "all_approaches.png", note=head_start)
    learning_curves("kick", [newest, "ppo"], "learning_curves.png", every_run=True, baseline="hand-written")
    learning_curves("kick", ["sac-model", "sac", "ppo"], "mbrl_curves.png", every_run=True)
    learning_curves(
        "kick",
        [*opus, "ppo"],
        "learning_curves_all.png",
        note="Green 4.x, blue 5.x, darker = newer. Dashed: only the runs that were not cut off.",
    )
    one_panel_each("kick", opus, "opus_generations.png")
    final_metrics("kick", [*opus, "ppo"], "kick_metrics.png")
    learning_curves(
        "flip", [newest, "ppo", "sac-model", "sac", "sac-1-update"], "flip_success_and_cost.png", metrics=2, cost=True
    )
