"""Plumbing check for live.py: no cheats reachable, scorer counts."""
import os, subprocess, sys, time
import bench
from microduck_mcp.sim.client import request as r
S = "/tmp/duckbench-t.sock"; sim = subprocess.Popen([sys.executable, "live.py", S])
try:
    for _ in range(60):
        if os.path.exists(S): break
        time.sleep(.5)
    time.sleep(1); q = lambda **k: r(dict(client="mcp", **k), S)
    print(r({"cmd": "bench_start", "seed": 600000}, S))
    s = q(cmd="state"); assert "ball_position_m" not in s and "ball_offset_m" not in s
    print({k: s.get(k) for k in ("ball_seen", "ball_remembered", "episode_over")})
    for c in ("push", "reset", "machine", "policy"): assert not q(cmd=c)["ok"], c
    assert q(cmd="camera", view="top")["view"] == "head"
    q(cmd="set_velocity", vx=0, vy=0, wz=1.5); time.sleep(4); s = q(cmd="state"); print(s["rpy_deg"], s["ball_remembered"])
    assert q(cmd="trick", name="kick_left", stage_ball=True)["ok"]; time.sleep(3.5)
    sc = r({"cmd": "bench_score"}, S)["score"]; print(sc); assert sc["kicks"] == 1 and not sc["success"]
    print("OK")
finally:
    sim.terminate()
