"""Score saved versions on starts nobody practised on."""

from collections import defaultdict

from duckbench.parallel import run_attempts
from duckbench.results import append_score, load_scores, saved_versions


def score(task, arms=None, processes=5, repeats=1, limit=None):
    """Score every saved version that has no score yet. Safe to stop and restart."""
    done = load_scores(task.name)
    todo = [v for v in saved_versions(task.name) if v not in done and (not arms or v.arm in arms)]
    print(f"{len(todo)} versions to score")
    seeds = list(task.eval_seeds)[:limit]
    for start in range(0, len(todo), 4):  # a few at a time, so little is lost when stopped
        batch = todo[start : start + 4]
        jobs = [(v, task.name, str(v.path), seed, repeat, None) for repeat in range(repeats) for v in batch for seed in seeds]
        episodes = defaultdict(list)
        for version, result in run_attempts(jobs, processes):
            episodes[version].append(result)
        for version in batch:
            rows = sorted(episodes[version], key=lambda e: (e["repeat"], e["seed"]))
            append_score(version, rows)
            errors = sum("error" in str(e.get("reason")) for e in rows)
            print(
                f"{version.arm}/{version.run} after {version.attempts}: {sum(e['success'] for e in rows)} of {len(rows)}"
                + (f", {errors} controller errors" if errors else ""),
                flush=True,
            )
