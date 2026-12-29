"""Known answers: Claude's landed flips must earn the big reward through the learners' Env; standing still must not."""
import time; from fliprl import *; from flip import *; from evaluate import load_py
e = Env(1); src = open("runs/flip080_1/v07.py").read(); act = load_py(src)
def play(ctl):
    e.reset(); mem, tot, rows, d = {}, 0, 0, 0
    while not d:
        a = ctl(e.s.observe(), mem); u = np.arctanh(np.clip((np.array([a.get(k, STAND[i]) if a.get(k) is not None else STAND[i] for i, k in enumerate(KEYS)]) - STAND) / 2.5, -.999, .999))
        o, r, d, res = e.step(u, a.get("balance", False)); tot += r; rows += 1; assert o.shape == (NOBS,) and np.isfinite(o).all() and np.abs(o).max() < 12, o
    return round(tot, 1), rows, res["success"], res["first_touch"], res["end_rot"]
t = time.time(); F1 = [play(act) for _ in range(6)]; print("Claude's flip at half its control rate:", F1); print("stand still:", play(lambda o, m: {})); print("balance:", play(lambda o, m: {"balance": True})); g = np.random.default_rng(0)
print("random:", [play(lambda o, m: dict(zip(KEYS, STAND + g.normal(0, 1, 5)))) for _ in range(4)]); print("sec per attempt %.2f" % ((time.time() - t) / 12))
