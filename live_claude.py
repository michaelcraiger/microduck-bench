"""Claude drives the duck itself through microduck-mcp, a few trials, keeping notes.
    live_claude.py <chain> <trials>
"""
import json, os, re, subprocess, sys, tempfile, time
from pathlib import Path
from bench import ROOT
from microduck_mcp.sim.client import request
from claude_arm import MODEL

TOOLS = ["duck_state", "duck_drive", "duck_look", "duck_stop", "duck_camera", "duck_trick"]
TASK = '''You are driving a small simulated biped robot (25 cm) live through the duck_* tools. The simulation runs in real time while you think.
TASK: an orange ball (radius 3.5 cm) lies 0.35-0.90 m away in ANY direction. Find it, walk to it and kick it so it moves at least 0.30 m, without falling.
Limits: 60 s of motion and 300 s in total. Pushing the ball by walking into it does not count: only a kick started while the ball is still counts.
Facts: kicks are duck_trick kick_left / kick_right; the ball is NEVER placed at the foot for you, whatever the tool text says. A kick connects when the ball is
about 0.06-0.10 m forward and 0.02-0.065 m to the side of the kicking foot (left foot: positive left). It needs a level head and a stopped robot.
duck_state gives ball_seen (camera now) and ball_remembered (last sighting carried forward by odometry, relative to the trunk; None until first seen).
The walk does not track commands exactly and small commands may do nothing. The robot's own beak blocks the lower part of the camera image.
Prefer duck_drive with duration_s so the robot stops while you think. duck_state shows episode_over when the attempt has ended: then stop.
Finish with a section "NOTES:" of at most 200 words: concrete lessons (numbers, not generalities) for your next attempt at this task from a different start.'''


def main(chain, trials):
    out = Path(f"runs/live{chain}"); out.mkdir(parents=True, exist_ok=True)
    sock = f"/tmp/duckbench-live{chain}.sock"
    sim = subprocess.Popen([sys.executable, "live.py", sock], stdout=subprocess.DEVNULL, stderr=open(out / "sim.err", "w"))
    cfg = json.dumps({"mcpServers": {"duck": {"command": "uv", "args": ["--directory", str(ROOT / "microduck-mcp"), "run", "--no-sync", "duck-mcp"],
                                              "env": {"DUCK_SIM_SOCKET": sock}}}})
    notes, log = "", []
    try:
        for _ in range(60):
            if os.path.exists(sock): break
            time.sleep(0.5)
        for t in range(trials):
            prompt = TASK + (f"\n\nYour notes from earlier attempts:\n{notes}" if notes else "")
            request({"cmd": "bench_start", "seed": 600_000 + 100 * chain + t}, sock)
            r = subprocess.run(["claude", "-p", "--model", MODEL, "--tools", "", "--strict-mcp-config", "--mcp-config", cfg, "--setting-sources", "",
                                "--allowedTools", ",".join(f"mcp__duck__{x}" for x in TOOLS), "--no-session-persistence", "--max-budget-usd", "3",
                                "--output-format", "json"], input=prompt, capture_output=True, text=True, timeout=600, cwd=tempfile.mkdtemp())
            res = request({"cmd": "bench_score"}, sock)
            j = json.loads(r.stdout) if r.stdout.strip().startswith("{") else dict(result=r.stdout + r.stderr)
            s, text = res["score"], j.get("result") or ""
            m = re.search(r"NOTES:?\**\s*(.*)", text, re.S)
            notes = (notes + f"\n\nAttempt {t + 1} (scorer: {'SUCCESS' if s['success'] else 'FAILED, ' + str(s['reason'] or 'gave up')}, "
                     f"{s['kicks']} kicks, best {s['best_kick_m']} m):\n" + (m.group(1) if m else text)[-1500:]).strip()
            log.append(dict(trial=t + 1, score=s, calls=len(res["calls"]), turns=j.get("num_turns"), cost_usd=j.get("total_cost_usd"), claimed=text[:600]))
            (out / "log.json").write_text(json.dumps(log, indent=1)); (out / f"calls{t + 1}.json").write_text(json.dumps(res["calls"]))
            (out / "notes.txt").write_text(notes)
            print(chain, t + 1, s, "calls", len(res["calls"]), "cost", j.get("total_cost_usd"), flush=True)
    finally:
        sim.terminate()


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
