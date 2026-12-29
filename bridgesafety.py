"""The bridge must leave the duck stopped however a run ends."""
import threading, time
import fake_duck as fd, kick_bridge as kb
from bench import quiet
walk = lambda o, m: dict(vx=0.3, wz=0.0, head_down=0.2, kick=None)
def case(name, act, event=None, seconds=4, dry=False, held=False):
    with quiet(): duck = fd.FakeDuck(10_000)
    box, stop, moved = {}, threading.Event(), []
    if held:
        real = duck.state; duck.state = lambda: {**real(), "policy": "held"}
    handle = duck._handle
    def spy(c, n, m):
        moved.append((m["method"], (m.get("params") or {}).get("vx"))); handle(c, n, m)
    duck._handle = spy
    def go():
        b = kb.Bridge(act, f"{duck.dir}/robotd.sock", f"{duck.dir}/media.sock", dry=dry, log=lambda *a: None)
        try: box["end"] = b.run(seconds)
        except Exception as e: box["end"] = "raised " + repr(e)
        finally: time.sleep(.3); stop.set()
    threading.Thread(target=go, daemon=True).start()
    def until(d):
        if event and d.sim.sim_time > 2: event(d)
        return stop.is_set()
    with quiet(): duck.run(1.0, until)
    sent = [v for k, v in moved if k == "robot.move"]
    print(f"{name:22s} ended: {box['end']!r:60s} walk commands {len(sent)}, last {sent[-1] if sent else None}, robot.stop sent {any(k == 'robot.stop' for k, _ in moved)}")
def fall(d):
    real = d.state
    if not hasattr(d, "f"): d.f = 1; d.state = lambda: {**real(), "safety": dict(fallen=True, limp=False)}
def freeze(d): d.subs.clear()
def blind(d):
    while d.eyes: d.eyes.pop().shutdown(2)
def crash(o, m):
    if o["time_s"] > 1: raise ValueError("controller bug")
    return walk(o, m)
case("time limit", walk, seconds=2); case("fall", walk, fall); case("robot state freezes", walk, freeze); case("camera goes away", walk, blind)
case("controller crashes", crash); case("dry run", walk, seconds=2, dry=True); case("not standing", walk, held=True)
