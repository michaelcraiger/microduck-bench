"""Claude drives the robot itself through microduck-mcp's tools, in real time, keeping notes between attempts.

python -m duckbench.tasks.kick.live <run> <attempts>      costs money
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from microduck_mcp.sim.client import request
from microduck_mcp.sim.server import run_loop, serve_socket

from duckbench.paths import MICRODUCK_MCP, RUNS
from duckbench.tasks.kick.sim import KickSim, quiet

MODEL = "claude-opus-5-6"
TOOLS = ["duck_state", "duck_drive", "duck_look", "duck_stop", "duck_camera", "duck_trick"]
FIRST_SEED = 600_000


class LiveSim(KickSim):
    """The same starts, camera and scorer. The true ball position and staged kicks are out of reach."""

    armed, score, _last_ball = False, {"reason": None}, None  # read by the server before the first start

    def get_state(self):
        state, obs = super().get_state(), self.observe()
        for key in ("ball_position_m", "ball_offset_m"):
            state.pop(key, None)
        state["ball_remembered"] = {
            k: None if obs[k] is None else round(obs[k], 3) for k in ("ball_forward_m", "ball_left_m", "ball_age_s")
        }
        state["episode_over"] = self.score["reason"]
        return state

    def _judge(self):
        if self.armed:
            super()._judge()

    def handle(self, message):
        command = message.get("cmd")
        if command == "bench_start":
            self.armed = False
            self.start(int(message["seed"]))
            self.armed, self.calls = True, []
            return {"ok": True}
        if command == "bench_score":
            return {"ok": True, "score": dict(self.score), "calls": list(self.calls)}
        if self.armed and command != "state":
            self.calls.append(dict(message))
        if command == "trick":
            if message.get("name") not in ("kick_left", "kick_right"):
                return {"ok": False, "error": "only kick_left and kick_right are available"}
            message = {**message, "stage_ball": False}
        elif command == "camera":
            message = {**message, "view": "head"}
        elif command not in ("state", "set_velocity", "look", "ping"):
            return {"ok": False, "error": f"{command} is not available in this benchmark"}
        return super().handle(message)


def serve(socket_path):
    sim, stop = LiveSim(camera=True), threading.Event()
    serve_socket(sim, socket_path, stop)
    with quiet():
        run_loop(sim, realtime=True, stop=stop)


def start_server(socket_path, **popen):
    server = subprocess.Popen([sys.executable, "-m", "duckbench.tasks.kick.live", "--serve", socket_path], **popen)
    for _ in range(60):
        if os.path.exists(socket_path):
            return server
        time.sleep(0.5)
    server.terminate()
    raise RuntimeError("the simulator did not start")


def ask(prompt, socket_path):
    duck = {
        "command": "uv",
        "args": ["--directory", str(MICRODUCK_MCP), "run", "--no-sync", "duck-mcp"],
        "env": {"DUCK_SIM_SOCKET": socket_path},
    }
    command = [
        "claude",
        "-p",
        "--model",
        MODEL,
        "--tools",
        "",
        "--strict-mcp-config",
        "--mcp-config",
        json.dumps({"mcpServers": {"duck": duck}}),
        "--setting-sources",
        "",
        "--allowedTools",
        ",".join(f"mcp__duck__{t}" for t in TOOLS),
        "--no-session-persistence",
        "--max-budget-usd",
        "3",
        "--output-format",
        "json",
    ]
    done = subprocess.run(command, input=prompt, capture_output=True, text=True, timeout=600, cwd=tempfile.mkdtemp())
    return json.loads(done.stdout) if done.stdout.strip().startswith("{") else dict(result=done.stdout + done.stderr)


def drive(run, attempts):
    out = RUNS / "kick" / "live" / str(run)
    out.mkdir(parents=True, exist_ok=True)
    task, notes, log = (Path(__file__).parent / "live_prompt.txt").read_text(), "", []
    socket_path = os.path.join(tempfile.mkdtemp(prefix="duck"), "sim.sock")
    server = start_server(socket_path, stdout=subprocess.DEVNULL)
    try:
        for i in range(attempts):
            request({"cmd": "bench_start", "seed": FIRST_SEED + 100 * run + i}, socket_path)
            reply = ask(task + (f"\n\nYour notes from earlier attempts:\n{notes}" if notes else ""), socket_path)
            result = request({"cmd": "bench_score"}, socket_path)
            score, text = result["score"], reply.get("result") or ""
            lesson = re.search(r"NOTES:?\**\s*(.*)", text, re.S)
            outcome = "SUCCESS" if score["success"] else f"FAILED, {score['reason'] or 'gave up'}"
            notes = (
                f"{notes}\n\nAttempt {i + 1} (scorer: {outcome}, {score['kicks']} kicks, best {score['best_kick_m']} m):\n"
                + (lesson[1] if lesson else text)[-1500:]
            ).strip()
            log.append(
                dict(
                    trial=i + 1,
                    score=score,
                    calls=len(result["calls"]),
                    turns=reply.get("num_turns"),
                    cost_usd=reply.get("total_cost_usd"),
                    claimed=text[:600],
                )
            )
            (out / "log.json").write_text(json.dumps(log, indent=1))
            (out / "notes.txt").write_text(notes)
            print(i + 1, outcome, f"{len(result['calls'])} calls", flush=True)
    finally:
        server.terminate()


if __name__ == "__main__":
    if sys.argv[1] == "--serve":
        serve(sys.argv[2])
    else:
        drive(int(sys.argv[1]), int(sys.argv[2]))
