"""Live simulator for `Claude drives`: microduck-mcp's own server and tools, but on
BenchSim, so starts, camera and scorer are the shared ones. The sim runs in real
time while the model thinks. God-mode fields and staged kicks are removed.
    live.py <socket>    then: {"cmd": "bench_start", "seed": N} / {"cmd": "bench_score"}
"""
import sys, threading
from bench import BenchSim, quiet
from microduck_mcp.sim.server import run_loop, serve_socket

HIDDEN = ("ball_position_m", "ball_offset_m")


class LiveSim(BenchSim):
    armed, _last_w, score = False, None, {"reason": None}
    def get_state(self):
        s = super().get_state()
        for k in HIDDEN:
            s.pop(k, None)
        o = self.observe()             # same remembered estimate the other contestants get
        s["ball_remembered"] = {k: None if o[k] is None else round(o[k], 3)
                                for k in ("ball_forward_m", "ball_left_m", "ball_age_s")}
        s["episode_over"] = self.score["reason"]
        return s

    def _judge(self):
        if self.armed:
            super()._judge()

    def handle(self, req):
        cmd = req.get("cmd")
        if cmd == "bench_start":
            self.armed = False; self.start(int(req["seed"])); self.armed = True; self.calls = []
            return {"ok": True}
        if cmd == "bench_score":
            return {"ok": True, "score": dict(self.score), "calls": list(self.calls)}
        if self.armed and cmd != "state":
            self.calls.append(dict(req))
        if cmd == "trick":
            if req.get("name") not in ("kick_left", "kick_right"):
                return {"ok": False, "error": "only kick_left and kick_right are available"}
            req = {**req, "stage_ball": False}
        elif cmd == "camera":
            req = {**req, "view": "head"}
        elif cmd not in ("state", "set_velocity", "look", "ping"):
            return {"ok": False, "error": f"{cmd} is not available in this benchmark"}
        return super().handle(req)


if __name__ == "__main__":
    sim, stop = LiveSim(camera=True), threading.Event()
    serve_socket(sim, sys.argv[1], stop)
    with quiet():
        run_loop(sim, realtime=True, stop=stop)
