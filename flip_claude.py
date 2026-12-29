"""Claude writes a backflip controller, watches 3 practice attempts per round, revises.
    flip_claude.py <platform height m> <chain> <rounds>
"""
import json, re, sys
from pathlib import Path
from claude_arm import ask, MODEL
from evaluate import load_py
from flip import FlipSim, episode

TASK = '''You are writing the controller that makes a small biped robot do a BACKFLIP in a physics simulator (MuJoCo, real servo model).
SETUP: the robot (0.82 kg, 25 cm tall) stands on a platform %(h).2f m high with its BACK to the drop; its heels are about 1 cm from the edge.
Below is a cushioned gym mat, 2.4 m long. Free fall over %(h).2f m takes %(tf).2f s.
SUCCESS: it leaves the platform, passes upside down (rotation 150..210 deg) while touching NOTHING, the FIRST thing to touch the mat is a foot
(both feet is ideal), and it ends upright (total rotation 330..390 deg) standing still on its feet only for the last second. The attempt lasts 5 s.

Write `def act(obs, mem):`, called 50 times per second. `mem` is a dict that persists within an attempt. Return a dict of joint angle targets in radians,
applied to both legs symmetrically: hip, knee, ankle (each -1.57..1.57), neck (-1.57..1.05), head (-1.57..1.57). Omitted keys keep their last target.
Targets may overshoot the limits up to +-2.5 to push harder. Alternatively return {"balance": True}: the robot's own learned balance policy then drives
all joints for that step (it can stand, step to catch itself, and recover from moderate tilts; it cannot flip). Use it after landing.
obs keys: time_s; rotation_deg (body pitch, 0 upright, POSITIVE = rotating backward, unwrapped, so a full backflip ends near 360);
rate_dps (backward rotation rate); accel_g (accelerometer magnitude: ~1 at rest, ~0 in free fall, large on impact); hip, knee, ankle, neck, head (measured angles).

Robot facts (sole centre relative to the trunk origin, metres; com = whole-robot centre of mass; I = pitch inertia, kg m2):
 stand  hip -.458 knee -.005 ankle .453 neck .349 head .349: sole fwd .007 up -.113, com fwd .001 up .020, I .0048
 hip .20 (rest as stand): sole fwd -.050 up -.095   | knee .8: sole fwd .041 up -.078 (toe up)  | knee -.8: sole fwd -.041 up -.113 (toe down)
 ankle .9: toe points down, heel up                 | neck 1.0: com fwd -.015 up .013            | neck -1.0: com fwd .030 up .001
 head 1.0: com fwd .008 up .016                     | head -1.0: com fwd -.013 up .014
 tuck A hip -1.5 knee 1.5 ankle 0: sole fwd .028 up .004, I .0035  | with neck 1.0 head 1.5 as well: I .0023
 tuck B hip 1.5 knee -1.5 ankle 0: sole fwd -.034 up .074, I .0026
The feet are 5 cm long. The head is heavy (about 38%% of the mass). Servos are weak and slow: about %(tq).2f N m stall torque per joint, 10-15 rad/s at best, less under
load, and commands act 15-30 ms late. A standing jump is only 1-3 cm, so most of the airtime must come from the drop, and much of the spin from toppling
backward over the edge plus a well-timed push. Each attempt starts with small random differences in pose, position, friction and battery voltage.
Only `import math` and basic builtins are available. Reply with one ```python code block containing the complete code, nothing else.'''


def compact(tr):
    f = lambda v: "-" if v is None else (v if isinstance(v, str) else f"{v:.2f}")
    rows = ["t rot rate accel | x z(trunk) contact | measured hip knee ankle neck head | commanded hip knee ankle neck head"]
    ks = ("hip", "knee", "ankle", "neck", "head")
    for i, (o, a, x, z, c) in enumerate(tr):
        if i % 2 == 0 and o["time_s"] < 1.6 or i % 20 == 0:
            cmd = "BALANCE" if a.get("balance") else " ".join(f(a.get(k)) for k in ks)
            rows.append(f"{o['time_s']:.2f} {o['rotation_deg']:.0f} {o['rate_dps']:.0f} {o['accel_g']:.1f} | {x:.2f} {z:.2f} {c} | " + " ".join(f(o[k]) for k in ks) + " | " + cmd)
    return "\n".join(rows)


def main(h, chain, rounds):
    out = Path(f"runs/flip{round(h * 100):03d}_{chain}"); out.mkdir(parents=True, exist_ok=True)
    sim, hist, log = FlipSim(h), [], []
    task = TASK % dict(h=h, tf=(2 * h / 9.81) ** .5, tq=float(sim.m.actuator_forcerange[:, 1].max()))
    for r in range(rounds):
        p = task
        if hist:
            p += "\n\nYour previous versions and what happened in practice:\n" + "\n\n".join(
                x if i >= len(hist) - 2 else x.split("\nTRACE")[0] for i, x in enumerate(hist))
            p += "\n\nWork out from the numbers what went wrong and write an improved complete version."
        try:
            text, cost, ms = ask(p, MODEL)
        except Exception as e:
            print(h, chain, r, "call failed", str(e)[:200], flush=True); continue
        g = re.search(r"```(?:python)?\n(.*?)```", text, re.S); code = g.group(1) if g else text
        (out / f"v{r:02d}.py").write_text(code); res, blocks = [], []
        for k in range(3):
            tr = []
            try:
                s = episode(sim, 700_000 + 1000 * chain + 3 * r + k, load_py(code), tr)
            except Exception as e:
                s = dict(success=False, error=repr(e))
            res.append(s); blocks.append(f"attempt {k + 1}: {s}\nTRACE\n{compact(tr)}" if k == 0 else f"attempt {k + 1}: {s}")
        # summaries first, one full trace last, so older versions keep every summary
        hist.append(f"=== VERSION {r} ===\n```python\n{code}```\n" + "\n".join(blocks[1:] + blocks[:1]))
        log.append(dict(round=r, res=res, cost_usd=cost, think_s=round((ms or 0) / 1000)))
        (out / "log.json").write_text(json.dumps(log, indent=1))
        b = max(res, key=lambda s: (s["success"], s.get("end_rot", -999)))
        print(h, chain, r, [x["success"] for x in res], {k: b.get(k) for k in ("airborne_inverted", "air_s", "air_rot", "touchdown_rot", "first_touch", "end_rot", "standing_s", "clean", "error")}, round(cost or 0, 2), flush=True)


if __name__ == "__main__":
    main(float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
