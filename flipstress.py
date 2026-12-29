"""How brittle are the finished flips? Same altered ducks for everyone.  flipstress.py"""
import json, multiprocessing as mp
import mujoco, numpy as np
import flip
from flip import HERE, FlipSim, ip
from evaluate import load_py
from fliprl import H, load_act
WHO = {**{f"claude{i}": f"runs/flip080_{i}/v07.py" for i in (1, 2)}, **{f"ppo{i}": str(next((HERE / f"runs/fr_ppo{i}").glob("final_ep*.pt")).relative_to(HERE)) for i in (1, 2, 3)}}
# one change at a time; units: x mass, x grip, volts, extra lag in 5 ms steps, sensed-angle bias deg, joint-sensor bias rad, start m from the edge
ONE = {"as trained": {}, "10% lighter": dict(mass=.9), "10% heavier": dict(mass=1.1), "20% heavier": dict(mass=1.2), "head 20% heavier": dict(head=1.2),
       "battery 0.5 V lower": dict(vin=-.5), "battery 1 V lower": dict(vin=-1.), "grip 30% lower": dict(grip=.7), "grip 50% lower": dict(grip=.5),
       "motors 10 ms slower": dict(lag=2), "motors 20 ms slower": dict(lag=4), "tilt sensor 5 deg off": dict(tilt=5.), "tilt sensor -5 deg off": dict(tilt=-5.), "joint sensors 0.05 rad off": dict(enc=.05),
       "starts 2 cm from edge": dict(x=.02), "platform 5 cm lower": dict(h=-.05), "platform 5 cm higher": dict(h=.05)}


def draw(seed, k):
    """A random duck. k=1 about what separate real robots might differ by (my guess), k=2 double that."""
    r = np.random.default_rng([seed, 77]); u = lambda s: float(r.uniform(-s, s)) * k
    return dict(mass=1 + u(.06), head=1 + u(.08), vin=u(.4), grip=1 + u(.2), lag=int(round(k * r.uniform(-.5, 1.5))), tilt=u(2.5), enc=u(.025), x=k * float(r.uniform(0, .006)), h=u(.015))


class Stress(FlipSim):
    def __init__(self, h):
        super().__init__(H + h); m = self.m; self.base = m.body_mass.copy(), m.body_inertia.copy(), self.fric0.copy()
        b, self.heads = m.body("head_pitch").id if "head_pitch" in [m.body(i).name for i in range(m.nbody)] else None, []
        j = m.jnt_bodyid[m.joint("head_pitch").id]
        for i in range(m.nbody):
            q = i
            while q and q != j: q = m.body_parentid[q]
            if q == j: self.heads.append(i)
    def begin(self, seed, p):
        self.p, m = p, self.m; M, I, F = self.base; s = np.full(m.nbody, p.get("mass", 1.)); s[self.heads] *= p.get("head", 1.)
        m.body_mass[:] = M * s; m.body_inertia[:] = I * s[:, None]; mujoco.mj_setConst(m, self.d); self.fric0 = F * p.get("grip", 1.)
        flip.HEEL_GAP = .01 + p.get("x", 0.); ip.BAM_DELAY_MIN_LAG, ip.BAM_DELAY_MAX_LAG = 3 + p.get("lag", 0), 6 + p.get("lag", 0)
        r = FlipSim.start(self, seed); self.ctl.model.actuator.vin += p.get("vin", 0.); return r
    def start(self, seed): return self
    def observe(self):
        o = super().observe(); o["rotation_deg"] += self.p.get("tilt", 0.)
        for k in ("hip", "knee", "ankle", "neck", "head"): o[k] += self.p.get("enc", 0.)
        return o


_s = {}
def job(j):
    who, cond, seed, p = j; h = round(p.get("h", 0.), 2); s = _s.get(h) or _s.setdefault(h, Stress(h)); s.begin(seed, p)
    f = WHO[who]; return who, cond, flip.episode(s, seed, load_py(open(f).read()) if f.endswith(".py") else load_act(f, seed=seed))


if __name__ == "__main__":
    J = [(w, c, s, p) for c, p in ONE.items() for w in WHO for s in range(20000, 20060)]
    J += [(w, f"random duck x{k}", s, draw(s, k)) for k in (1, 2) for w in WHO for s in range(20000, 20090)]
    R = {}
    with mp.get_context("spawn").Pool(8) as pool:
        for w, c, r in pool.imap_unordered(job, J, chunksize=4): R.setdefault(c, {}).setdefault(w, []).append(r)
    json.dump(R, open("runs/flip_stress.json", "w"))
    pc = lambda v, k: 100 * np.mean([r[k] for r in v])
    print(f"{'':28s}{'Claude':>8s} each      {'PPO':>8s} each          clean: Claude PPO")
    for c in R:
        g = {a: [pc(R[c][w], "success") for w in WHO if w.startswith(a)] for a in ("claude", "ppo")}; q = {a: np.mean([pc(R[c][w], "clean") for w in WHO if w.startswith(a)]) for a in g}
        print(f"{c:28s}{np.mean(g['claude']):7.0f}%", [round(x) for x in g["claude"]], f"{np.mean(g['ppo']):7.0f}%", [round(x) for x in g["ppo"]], f"   {q['claude']:.0f} {q['ppo']:.0f}")
