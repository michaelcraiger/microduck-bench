"""A language model writes the controller, sees how practice went, and rewrites it.

It only ever sees its own practice attempts. Scores on the held-out starts are computed later and never shown to it.
"""

import json
import re
import subprocess
import tempfile

from duckbench.controllers import load_code
from duckbench.paths import RUNS
from duckbench.results import PRACTICE_PER_ROUND

FULL_TRACES = 2  # older versions keep only their summaries


def ask_claude(prompt, model, budget_usd=2):
    """Returns (reply, dollars, milliseconds)."""
    command = [
        "claude",
        "-p",
        "--model",
        model,
        "--tools",
        "",
        "--strict-mcp-config",
        "--setting-sources",
        "",
        "--no-session-persistence",
        "--max-budget-usd",
        str(budget_usd),
        "--output-format",
        "json",
    ]
    done = subprocess.run(command, input=prompt, capture_output=True, text=True, timeout=1800, cwd=tempfile.mkdtemp())
    if done.returncode:
        raise RuntimeError(f"claude failed: {done.stdout[-400:]} {done.stderr[-400:]}")
    reply = json.loads(done.stdout)
    usage = reply["modelUsage"]
    answered = max(usage, key=lambda m: usage[m]["outputTokens"])
    if answered != model:  # the CLI silently redirects retired models
        raise RuntimeError(f"asked for {model}, got {answered}")
    return reply["result"], reply.get("total_cost_usd"), reply.get("duration_ms")


def build_prompt(task, history):
    if not history:
        return task.prompt()
    recent = len(history) - FULL_TRACES
    versions = [text if i >= recent else text.split("\nTRACE")[0] for i, text in enumerate(history)]
    return "\n\n".join([task.prompt(), task.history_intro + "\n" + "\n\n".join(versions), task.history_outro])


def extract_code(reply):
    block = re.search(r"```(?:python)?\n(.*?)```", reply, re.S)
    return block[1] if block else reply


def practise(task, sim, code, seeds):
    """Returns (results, traces). Code that cannot run fails every attempt."""
    results, traces = [], []
    for seed in seeds:
        trace = []
        try:
            result = task.episode(sim, seed, load_code(code), trace=trace)
        except Exception as e:
            result = dict(seed=seed, success=False, reason=f"code failed: {e!r}")
        results.append(result)
        traces.append(trace)
    return results, traces


def write(task, model, run, rounds, ask=ask_claude, out=None):
    out = out or RUNS / task.name / model / str(run)
    out.mkdir(parents=True, exist_ok=True)
    sim, history, log = task.make_sim(), [], []
    for r in range(rounds):
        attempts = r * PRACTICE_PER_ROUND
        try:
            reply, cost, ms = ask(build_prompt(task, history), model)
        except RuntimeError as e:
            print(f"round {r} skipped: {e}", flush=True)
            continue
        code = extract_code(reply)
        (out / f"ep{attempts:06d}.py").write_text(code)
        first = task.practice_seed + 1000 * run + attempts
        results, traces = practise(task, sim, code, range(first, first + PRACTICE_PER_ROUND))
        history.append(f"=== VERSION {r} ===\n```python\n{code}```\n" + task.feedback(results, traces))
        log.append(dict(round=r, practice=results, cost_usd=cost or 0, think_s=round((ms or 0) / 1000)))
        (out / "log.json").write_text(json.dumps(log, indent=1))
        print(
            f"{model} run {run} round {r}: {sum(e['success'] for e in results)} of {len(results)}, ${cost or 0:.2f}", flush=True
        )
