"""Bridge + controller against the stand-in duck on the unseen starts: bridgetest.py <controller> <n> [speed]"""
import collections, multiprocessing as mp, sys
import fake_duck as fd, kick_bridge as kb
from bench import *
from evaluate import load_py
def job(a):
    src, seed, speed = a; out = []
    with quiet(): duck = fd.FakeDuck(seed)
    br = kb.Bridge.__new__(kb.Bridge); box = {}
    def drive():
        try:
            b = kb.Bridge(load_py(open(src).read()), f"{duck.dir}/robotd.sock", f"{duck.dir}/media.sock", log=lambda *x: out.append(" ".join(map(str, x))))
            err = box.setdefault("err", [])
            real = b._on_ball
            def spy(m, p):
                real(m, p)
                if p.get("seen") and b.visible:
                    w = duck._world(duck.sim.ball()); err.append(math.hypot(b.ball[0] - w[0], b.ball[1] - w[1]))
            b._on_ball = spy; b.media.on = spy
            box["end"] = b.run(60)
        except Exception as e: box["end"] = repr(e)
    t = fd.threading.Thread(target=drive, daemon=True); t.start()
    with quiet(): duck.run(speed, until=lambda d: d.sim.score["done"] or "end" in box)
    s = duck.sim.score
    return dict(seed=seed, success=s["success"], reason=s["reason"] or box.get("end"), kicks=s["kicks"], sim_s=s["sim_s"], refused=duck.errors[:2], log=out[:3],
                ball_err_cm=round(100 * float(np.median(box.get("err") or [9]))))
if __name__ == "__main__":
    n, sp = int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
    with mp.get_context("spawn").Pool(8) as pool: R = pool.map(job, [(sys.argv[1], s, sp) for s in EVAL_SEEDS[:n]], chunksize=1)
    print("kicked it:", sum(r["success"] for r in R), "/", n, collections.Counter(r["reason"] for r in R), "median ball position error cm", np.median([r["ball_err_cm"] for r in R]))
    for r in R:
        if not r["success"] or r["refused"] or n <= 8: print(r)
