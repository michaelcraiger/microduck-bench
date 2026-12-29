"""How brittle are the finished kick controllers? Same altered ducks and cameras for everyone.  kickstress.py [quick]"""
import json, math, sys, time, multiprocessing as mp
import mujoco, numpy as np
import evaluate as ev
from bench import BenchSim, episode
from curves import HERE
WHO = {**{f"claude{i}": f"py:runs/claude{i}/ep000015.py" for i in (1, 2, 3)}, **{f"ppo{i}": "ppo:" + str(max((HERE / f"runs/ppo{i}").glob("final_ep*.pt"), key=lambda p: p.stem)) for i in (1, 2, 3)}}
ONE = {"as trained": {}, "20% heavier": dict(mass=1.2), "battery 1 V lower": dict(vin=-1.), "grip 50% lower": dict(grip=.5), "motors 20 ms slower": dict(lag=4),
       "ball reads 15% too far": dict(rng=1.15), "ball reads 15% too near": dict(rng=.85), "ball direction 5 deg off": dict(brg=5.), "camera misses 40% of looks": dict(miss=.4)}


def draw(seed, k):
    r = np.random.default_rng([seed, 78]); u = lambda s: float(r.uniform(-s, s)) * k
    return dict(mass=1 + u(.06), vin=u(.4), grip=1 + u(.2), lag=int(round(k * r.uniform(-.5, 1.5))), rng=1 + u(.07), brg=u(2.5), miss=k * float(r.uniform(0, .2)))


class Stress(BenchSim):
    p, base = {}, None
    def start(self, seed, rep=0):
        m, p = self.model, self.p
        if self.base is None: self.base = m.body_mass.copy(), m.body_inertia.copy(), m.geom_friction.copy(), self.bam_ctrl.model.actuator.vin
        M, I, F, V = self.base; s = np.full(m.nbody, p.get("mass", 1.)); b = m.jnt_bodyid[next(j for j in range(m.njnt) if m.jnt_qposadr[j] == self.policy.ball_qpos_adr)] if hasattr(self.policy, "ball_qpos_adr") else 0; s[b] = 1.
        m.body_mass[:] = M * s; m.body_inertia[:] = I * s[:, None]; m.geom_friction[:] = F * p.get("grip", 1.); mujoco.mj_setConst(m, self.data)
        self.bam_ctrl.model.actuator.vin = V + p.get("vin", 0.); d = self.policy.bam_delay; d.min_lag, d.max_lag = 3 + p.get("lag", 0), 6 + p.get("lag", 0)
        self.drop = np.random.default_rng([seed, 79]); super().start(seed, rep)
        d.history = [d.command.copy()] * (d.max_lag + 1)
    def _look(self):
        if self.p.get("miss") and self.drop.random() < self.p["miss"]: self._ball_seen = {**self._ball_seen, "visible": False}; return
        super()._look()
    def observe(self):
        o = super().observe()
        if o["ball_forward_m"] is not None:
            a, k = math.radians(self.p.get("brg", 0.)), self.p.get("rng", 1.); f, l = o["ball_forward_m"], o["ball_left_m"]
            o["ball_forward_m"], o["ball_left_m"] = k * (f * math.cos(a) - l * math.sin(a)), k * (f * math.sin(a) + l * math.cos(a))
        return o


_s = None
def job(j):
    global _s
    w, c, seed, p = j; _s = _s or Stress(camera=True); _s.p = p
    return w, c, episode(_s, seed, **ev.make(WHO[w], seed))


if __name__ == "__main__":
    q = len(sys.argv) > 1; n1, n2 = (2, 0) if q else (20, 30)
    J = [(w, f"random duck x{k}", s, draw(s, k)) for k in (1, 2) for s in range(10000, 10000 + n2) for w in WHO] + [(w, c, s, p) for c, p in ONE.items() for s in range(10000, 10000 + n1) for w in (("claude1", "ppo1") if q else WHO)]
    R, t = {}, time.time()
    with mp.get_context("spawn").Pool(6) as pool:
        for i, (w, c, r) in enumerate(pool.imap_unordered(job, J), 1):
            R.setdefault(c, {}).setdefault(w, []).append(r)
            if i % 100 == 0 or i == len(J):
                print(i, len(J), round(time.time() - t), "s", flush=True)
                if not q: json.dump(R, open("runs/kick_stress.json", "w"))
    for c in R:
        g = {a: [round(100 * np.mean([r["success"] for r in R[c][w]])) for w in WHO if w.startswith(a) and w in R[c]] for a in ("claude", "ppo")}
        print(f"{c:28s} Claude {np.mean(g['claude']):4.0f}% {g['claude']}   PPO {np.mean(g['ppo']):4.0f}% {g['ppo']}   errors", sum("error" in str(r["reason"]) for v in R[c].values() for r in v))
