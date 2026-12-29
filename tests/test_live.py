import os
import tempfile
import time

from duckbench.tasks.kick.live import request, start_server


def test_no_cheats_are_reachable_and_kicks_count():
    path = os.path.join(tempfile.mkdtemp(prefix="duck"), "sim.sock")
    server = start_server(path)
    try:

        def call(**message):
            return request(dict(client="mcp", **message), path)

        request({"cmd": "bench_start", "seed": 600_000}, path)
        assert not {"ball_position_m", "ball_offset_m"} & set(call(cmd="state"))
        for command in ("push", "reset", "machine", "policy"):
            assert not call(cmd=command)["ok"]
        assert call(cmd="camera", view="top")["view"] == "head"
        assert call(cmd="trick", name="kick_left", stage_ball=True)["ok"]
        time.sleep(3.5)
        score = request({"cmd": "bench_score"}, path)["score"]
        assert score["kicks"] == 1 and not score["success"]
    finally:
        server.terminate()
