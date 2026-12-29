"""Claude writes the controller, watches PRACTICE attempts per round, revises.

It sees only its own practice attempts (seeds never used for scoring). Held-out
scores are computed separately and never shown to it.
    claude_arm.py <replicate> <rounds> [model id]
"""
import json, re, subprocess, sys, tempfile
from pathlib import Path
from bench import BenchSim, episode, quiet
from evaluate import load_py

MODEL, PRACTICE = "claude-opus-5-6", 3
TASK = '''You are writing the high-level controller for a small biped robot (25 cm tall) in a physics simulator.
TASK: a ball (radius 3.5 cm) lies 0.35-0.90 m away in ANY direction. Find it, walk to it, and kick it so it moves at least 0.30 m,
without falling, within 60 s of motion. Pushing the ball by walking into it does not count: only a kick started while the ball is still counts.

Write `def act(obs, mem):`, called 5 times per second. `mem` is a dict that persists within an attempt. Return a dict:
  vx         forward speed command, m/s, -0.3..0.3
  wz         turn rate command, rad/s, -1.5..1.5, positive = left (counter-clockwise)
  head_down  head tilt, 0 (level) .. 0.6 rad (down); the camera moves with the head
  kick       None, "left" or "right"
A kick takes 3 s, during which act() is not listened to.
obs keys: ball_visible (bool); ball_forward_m, ball_left_m (ball position relative to the robot's trunk from the last camera sighting,
carried forward by the robot's own odometry; None until first seen); ball_age_s (time since last sighting, or None);
ball_speed_mps (or None); kicking (bool); head_down; x_m, y_m, yaw_rad (own odometry); time_s.
Known facts: the kick connects when the ball is about 0.06-0.10 m forward and 0.02-0.065 m to the side of the kicking foot
(left foot: positive ball_left_m). The kick needs a level head and a robot that has stopped. The walk is a learned gait: it does not track commands
exactly, and small commands may do nothing. The robot's own beak blocks the lower part of the camera image.
Only `import math` and basic builtins are available. Reply with one ```python code block containing the complete code, nothing else.'''


def ask(prompt, model=MODEL):
    r = subprocess.run(["claude", "-p", "--model", model, "--tools", "", "--strict-mcp-config", "--setting-sources", "",
                        "--no-session-persistence", "--max-budget-usd", "2", "--output-format", "json"],
                       input=prompt, capture_output=True, text=True, timeout=1800, cwd=tempfile.mkdtemp())
    if r.returncode:
        raise RuntimeError(f"claude failed: {r.stdout[-400:]} {r.stderr[-400:]}")
    j = json.loads(r.stdout)
    ran = max(j["modelUsage"], key=lambda k: j["modelUsage"][k]["outputTokens"])
    if ran != model:                                  # the CLI silently redirects retired ids
        raise RuntimeError(f"asked for {model}, got {ran}")
    return j["result"], j.get("total_cost_usd"), j.get("duration_ms")


def compact(trace):
    f = lambda v: "-" if v is None else f"{v:.2f}"
    rows = ["t visible fwd left age yaw | vx wz head kick"]
    keep = [i for i in range(len(trace)) if i % max(1, len(trace) // 45) == 0 or trace[i][1].get("kick")][:80]
    for i in keep:
        o, a = trace[i]
        rows.append(f"{o['time_s']:.1f} {int(o['ball_visible'])} {f(o['ball_forward_m'])} {f(o['ball_left_m'])} {f(o['ball_age_s'])} {o['yaw_rad']:.2f} | "
                    f"{f(a.get('vx'))} {f(a.get('wz'))} {f(a.get('head_down'))} {a.get('kick') or '-'}")
    return "\n".join(rows)


def main(rep, rounds, model=MODEL):
    out = Path(f"runs/claude{rep}" if model == MODEL else f"runs/{model.removeprefix('claude-')}_{rep}"); out.mkdir(parents=True, exist_ok=True)
    sim, history, log = BenchSim(camera=True), [], []
    for r in range(rounds):
        prompt = TASK
        if history:
            prompt += "\n\nYour previous versions and what happened in practice (each row of a trace is one decision):\n" + "\n\n".join(
                h if i >= len(history) - 2 else h.split("\nTRACE")[0] for i, h in enumerate(history))
            prompt += "\n\nWork out why attempts failed and write an improved complete version."
        text, cost, ms = ask(prompt, model)
        m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
        code = m.group(1) if m else text
        (out / f"ep{r * PRACTICE:06d}.py").write_text(code)
        try:
            act = load_py(code)
        except Exception as e:
            act = None; res = [dict(success=False, reason=f"code rejected: {e!r}")] * PRACTICE; blocks = [str(res[0])]
        if act:
            res, blocks = [], []
            for k in range(PRACTICE):
                tr = []
                s = episode(sim, 500_000 + 1000 * rep + r * PRACTICE + k, act, trace=tr)
                res.append(s)
                blocks.append(f"attempt {k + 1}: success={s['success']} ({s['reason']}), kicks tried {s['kicks']}, best kicked distance {s['best_kick_m']} m, "
                              f"{s['sim_s']} s\nTRACE\n{compact(tr)}")
        history.append(f"=== VERSION {r} ===\n```python\n{code}```\n" + "\n".join(blocks))
        log.append(dict(round=r, seen=r * PRACTICE, practice=[bool(x["success"]) for x in res], cost_usd=cost, think_s=round((ms or 0) / 1000)))
        (out / "log.json").write_text(json.dumps(log, indent=1))
        print(model, rep, log[-1], flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:])
