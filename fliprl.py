"""PPO, SAC, and SAC with a learned world model on the backflip (see FLIP_PROTOCOL.md).
    fliprl.py <ppo|model|twin> <seed> <attempts> <max minutes> <outdir> [json overrides]
"""
import json, math, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from mbrl import EnsLinear, mlp

H, REPEAT, NOBS, NA, PER = 0.8, 2, 14, 5, 6
CKPT_AT = [0, 10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000]
KEYS = ("hip", "knee", "ankle", "neck", "head"); STAND = np.array([-.458, -.005, .453, .349, .349])
CFG = dict(gamma=0.99, h_bal=0.1,
           utd=4, batch=256, tau=0.005, lr=3e-4, warm=1500, real=0.5, every=250, starts=2000, keep=20, ens=5,      # SAC, and its model
           plr=3e-4, T=128, epochs=8, mb=512, ent=.003, workers=4)                                                  # PPO


def vec(o, last):
    return np.array([o["time_s"] / 2.5 - 1, o["rotation_deg"] / 180 - 1, o["rate_dps"] / 500, min(o["accel_g"], 10) / 5 - 1,
                     *(o[k] for k in KEYS), *last], np.float32)


def command(u, k):
    """u: 5 numbers before tanh, centred on the standing pose. k=1 hands over to the balance policy."""
    t = np.clip(STAND + 2.5 * np.tanh(u), -2.5, 2.5)
    return ({"balance": True} if k else {}) | dict(zip(KEYS, map(float, t)))


class Env:
    def __init__(self, seed0):
        from flip import FlipSim
        self.s, self.n = FlipSim(H), seed0; self.reset()

    def reset(self):
        self.s.start(self.n); self.n += 1; self.last = np.zeros(NA); self.top = 0.0; self.inv = self.land = False; return vec(self.s.observe(), self.last)

    def step(self, u, k):
        from flip import END_S
        s, r, a = self.s, 0.0, command(u, k)
        for _ in range(REPEAT):
            s.observe() if _ else None; s.act(a); s._ctrl_step()
            if s.t >= END_S: break
        self.last = np.tanh(u); q, deg = s.s, math.degrees(s.rot)
        top = min(max(deg, self.top), 360); r += 4 * (top - self.top) / 360; self.top = top          # turning backward, paid once
        dead = q["bad_inversion"] or (q["first_touch"] is not None and q["first_touch"] != ["foot"])
        if q["airborne_inverted"] and not self.inv and not dead: r += 2; self.inv = True
        if q["first_touch"] == ["foot"] and not self.land:
            self.land = True; r += 3 * math.exp(-((q["touchdown_rot"] - 350) / 40) ** 2) if self.inv else 0
        if self.land and self.inv: r += .1 * (s.good > 0) + .02 * math.cos(s.rot)
        end = s.t >= END_S - 1e-6; res = s.result() if end or dead else None
        if dead: r -= 1
        elif end and res["success"]: r += 10
        return vec(s.observe(), self.last), r, float(end or dead), res


def worker(conn, seed0):
    E = [Env(seed0 + 100_000 * i) for i in range(PER)]; conn.send(np.stack([vec(e.s.observe(), e.last) for e in E]))
    while True:
        U, K = conn.recv(); out = [e.step(u, int(k)) for e, u, k in zip(E, U, K)]
        info = [(x[3]["success"], x[3]["airborne_inverted"] and not x[3]["bad_inversion"], x[3]["first_touch"] == ["foot"]) for x in out if x[2]]
        nxt = np.stack([e.reset() if x[2] else x[0] for e, x in zip(E, out)])
        conn.send((np.stack([x[0] for x in out]), nxt, np.array([x[1] for x in out], np.float32), np.array([x[2] for x in out], np.float32), info))


class Actor(nn.Module):
    """Gaussian joint targets (squashed) plus the balance switch; SAC's std depends on the state, PPO's does not."""
    def __init__(self, ppo=False):
        super().__init__(); self.ppo = ppo
        self.net = nn.Sequential(nn.Linear(NOBS, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 7)) if ppo else mlp(NOBS, 12)
        self.ls = nn.Parameter(torch.full((NA,), -.7))
        with torch.no_grad(): self.net[-1].weight.mul_(.01); self.net[-1].bias.zero_(); self.net[-1].bias[-2] = 2.5      # balance ~8% at first

    def dist(self, s):
        o = self.net(s); return o[..., :NA], self.ls.expand(*o.shape[:-1], NA) if self.ppo else o[..., NA:2 * NA].sub(.7).clamp(-5, 1), o[..., -2:].log_softmax(-1)

    def forward(self, s, gen=None):
        mu, ls, lk = self.dist(s); e = torch.randn(mu.shape, generator=gen); u = mu + ls.exp() * e
        return u, (-.5 * e ** 2 - ls - .5 * math.log(2 * math.pi) - 2 * (math.log(2) - u - F.softplus(-2 * u))).sum(-1), lk

    def logp(self, s, u, k):
        mu, ls, lk = self.dist(s); n = torch.distributions.Normal(mu, ls.exp())
        return n.log_prob(u).sum(-1) + lk.gather(-1, k[..., None])[..., 0], n.entropy().sum(-1) - (lk.exp() * lk).sum(-1)


class World(nn.Module):
    """Next sensor readings, reward and end-of-attempt, one decision ahead. Clock and own last targets are exact."""
    P = [1, 2, 3, 4, 5, 6, 7, 8]
    def __init__(self, e):
        super().__init__(); self.e = e; n = len(self.P) + 1
        self.l = nn.ModuleList([EnsLinear(e, NOBS + NA + 1, 200), EnsLinear(e, 200, 200), EnsLinear(e, 200, 2 * n + 1)]); self.n = n; self.register_buffer("sd", torch.ones(n))
    def forward(self, s, a, k):
        x = torch.cat([s, a, k[..., None].float()], -1)
        for l in self.l[:-1]: x = F.silu(l(x))
        o = self.l[-1](x); return o[..., :self.n], o[..., self.n:2 * self.n].clamp(-4, 2), o[..., -1]
    def target(self, s, s2, r): return torch.cat([(s2 - s)[..., self.P], r[..., None]], -1)
    def loss(self, s, a, k, r, s2, d):
        mu, ls, lg = self(s, a, k); y = self.target(s, s2, r) / self.sd
        return (.5 * ((y - mu) / ls.exp()) ** 2 + ls).sum(-1).mean() + F.binary_cross_entropy_with_logits(lg, d)
    @torch.no_grad()
    def step(self, s, a, k):
        n = len(s) // self.e * self.e; s, a, k = s[:n], a[:n], k[:n]; f = lambda x: x.reshape(self.e, -1, *x.shape[1:])
        mu, ls, lg = (x.flatten(0, 1) for x in self(f(s), f(a), f(k))); y = (mu + ls.exp() * torch.randn_like(mu)) * self.sd
        s2 = s.clone(); s2[:, self.P] += y[:, :-1]; s2[:, 0] += REPEAT * .02 / 2.5; s2[:, 3] = s2[:, 3].clamp(-1, 1); s2[:, 9:] = a
        end = (torch.rand_like(lg) < lg.sigmoid()) | (s2[:, 0] >= 1 - 1e-4); return n, (mu[:, -1] * self.sd[-1]).clamp(-1.5, 12), s2, end.float()


class Buf:
    def __init__(self, n): self.d = [torch.zeros(n, NOBS), torch.zeros(n, NA), torch.zeros(n, dtype=torch.long), torch.zeros(n), torch.zeros(n, NOBS), torch.zeros(n)]; self.n, self.i, self.cap = 0, 0, n
    def add(self, *x):
        ix = (self.i + torch.arange(len(x[0]))) % self.cap
        for d, v in zip(self.d, x): d[ix] = v
        self.i = (self.i + len(ix)) % self.cap; self.n = min(self.cap, self.n + len(ix))
    def sample(self, n): ix = torch.randint(self.n, (n,)); return [d[ix] for d in self.d]


def load_act(path, greedy=False, seed=0):
    """act(obs, mem) for flip.episode. Samples like training unless greedy; holds each decision for REPEAT ticks as in training."""
    sd = torch.load(path); net = Actor("net.0.weight" in sd and sd["net.0.weight"].shape[0] == 128); net.load_state_dict(sd); torch.set_num_threads(1); g = torch.Generator().manual_seed(seed)
    def act(o, mem):
        i = mem["i"] = mem.get("i", -1) + 1
        if i % REPEAT == 0:
            with torch.no_grad(): s = torch.from_numpy(vec(o, mem.get("last", np.zeros(NA)))); u, _, lk = net(s, g); u = net.dist(s)[0] if greedy else u
            k = int(lk.argmax()) if greedy else int(torch.multinomial(lk.exp(), 1, generator=g)); mem["last"] = np.tanh(u.numpy()); mem["a"] = command(u.numpy(), k)
        return mem["a"]
    return act


class Run:
    """Attempt counting, saving and logging shared by every learner."""
    def __init__(self, arm, seed, attempts, minutes, out, c):
        self.out = Path(out); self.out.mkdir(parents=True, exist_ok=True); self.max, self.mins, self.t0 = attempts, minutes, time.time()
        self.eps = self.steps = 0; self.recent = []; self.todo = [x for x in CKPT_AT if x <= attempts]; self.log = open(self.out / "log.jsonl", "w"); (self.out / "cfg.json").write_text(json.dumps(dict(c, arm=arm, seed=seed)))
        torch.manual_seed(seed); torch.set_num_threads(1); ctx = mp.get_context("spawn"); self.P, self.J = [], []
        for w in range(c["workers"] if arm == "ppo" else 1):
            a, b = ctx.Pipe(); j = ctx.Process(target=worker, args=(b, 1_000_000_000 + 10_000_000 * seed + 1_000_000 * w), daemon=True); j.start(); b.close(); self.P.append(a); self.J.append(j)
        self.obs = torch.from_numpy(np.concatenate([p.recv() for p in self.P]))
    def send(self, u, k):
        for w, p in enumerate(self.P): p.send((u[w * PER:(w + 1) * PER].numpy(), k[w * PER:(w + 1) * PER].numpy()))
    def recv(self, extra=None):
        g = [p.recv() for p in self.P]; o, nxt, r, d = (torch.from_numpy(np.concatenate([x[j] for x in g])) for j in range(4)); new = [i for x in g for i in x[4]]
        a = self.eps; self.eps += len(new); self.steps += len(o); self.recent = (self.recent + new)[-100:]; self.obs = nxt
        if new and a // 25 != self.eps // 25 and (self.eps < 3000 or a // 250 != self.eps // 250):
            m = lambda i: round(sum(bool(x[i]) for x in self.recent) / len(self.recent), 2)
            self.log.write(json.dumps(dict(min=round((time.time() - self.t0) / 60, 2), episodes=self.eps, steps=self.steps, success=m(0), inverted=m(1), feet_first=m(2), **(extra or {}))) + "\n"); self.log.flush()
        return o, r, d
    def save(self, net):
        while self.todo and self.eps >= self.todo[0]: torch.save(net.state_dict(), self.out / f"ep{self.todo.pop(0):06d}.pt")
        done = not self.todo or (time.time() - self.t0) / 60 > self.mins
        if done:
            torch.save(net.state_dict(), self.out / f"final_ep{self.eps:06d}.pt"); [j.terminate() for j in self.J]
        return done


def ppo(R, c):
    net = Actor(True); v = nn.Sequential(nn.Linear(NOBS, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1)); P = [*net.parameters(), *v.parameters()]
    opt = torch.optim.Adam(P, c["plr"], eps=1e-5); G, L, T = c["gamma"], .95, c["T"]
    while not R.save(net):
        B = []
        for _ in range(T):
            s = R.obs
            with torch.no_grad(): u, _, lk = net(s); k = torch.multinomial(lk.exp(), 1)[:, 0]; lp, _ = net.logp(s, u, k); val = v(s)[:, 0]
            R.send(u, k); _, r, d = R.recv(); B.append((s, u, k, lp, val, r, d))
        S, U, K, LP, V, RW, D = (torch.stack(x) for x in zip(*B)); adv = torch.zeros_like(RW); g = 0
        with torch.no_grad(): nv = v(R.obs)[:, 0]
        for t in reversed(range(T)): g = RW[t] + G * nv * (1 - D[t]) - V[t] + G * L * (1 - D[t]) * g; adv[t] = g; nv = V[t]
        ret = adv + V; S, U, K, LP, adv, ret = (x.flatten(0, 1) for x in (S, U, K, LP, adv, ret))
        for _ in range(c["epochs"]):
            for ix in torch.randperm(len(S)).split(c["mb"]):
                lp, ent = net.logp(S[ix], U[ix], K[ix]); ra = (lp - LP[ix]).exp(); ad = (adv[ix] - adv[ix].mean()) / (adv[ix].std() + 1e-8)
                loss = -torch.min(ra * ad, ra.clamp(.8, 1.2) * ad).mean() + .5 * F.mse_loss(v(S[ix])[:, 0], ret[ix]) - c["ent"] * ent.mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(P, .5); opt.step()


def sac(R, c, model):
    actor, mk = Actor(), lambda: nn.ModuleList([mlp(NOBS + NA, 2) for _ in range(2)]); q, qt = mk(), mk(); qt.load_state_dict(q.state_dict()); la = torch.tensor([math.log(.1)] * 2, requires_grad=True)
    oa, oq, ol = (torch.optim.Adam(p, c["lr"]) for p in (actor.parameters(), q.parameters(), [la])); real, img = Buf(300_000), Buf(c["starts"] * c["keep"]); W = World(c["ens"]); ow = torch.optim.AdamW(W.parameters(), 1e-3, weight_decay=1e-5)
    qs = lambda m, s, a: torch.stack([n(torch.cat([s, a], -1)) for n in m]).amin(0); upd = nimg = 0
    while not R.save(actor):
        s = R.obs
        with torch.no_grad(): u, _, lk = actor(s); k = torch.multinomial(lk.exp(), 1)[:, 0]
        R.send(u, k)
        if real.n >= c["warm"]:
            if model:
                if not W.sd.ne(1).any(): S, _, _, RW, S2, _ = [x[:real.n] for x in real.d]; W.sd.copy_(W.target(S, S2, RW).std(0).clamp(min=1e-2))
                for _ in range(PER): B = [torch.stack(x) for x in zip(*[real.sample(c["batch"]) for _ in range(c["ens"])])]; ow.zero_grad(); W.loss(*B).backward(); ow.step()
                if R.steps // c["every"] != (R.steps - PER) // c["every"] and R.steps > 2 * c["warm"]:
                    x = real.sample(c["starts"])[0]
                    with torch.no_grad(): uu, _, l2 = actor(x); kk = torch.multinomial(l2.exp(), 1)[:, 0]
                    n, r, x2, d = W.step(x, uu.tanh(), kk); img.add(x[:n], uu[:n].tanh(), kk[:n], r, x2, d); nimg += n
            for _ in range(c["utd"] * PER):
                nr = c["batch"] if img.n == 0 else int(c["real"] * c["batch"]); B = real.sample(nr)
                if nr < c["batch"]: B = [torch.cat(x) for x in zip(B, img.sample(c["batch"] - nr))]
                S, A, K, RW, S2, D = B; al = la.exp().detach()
                with torch.no_grad(): u2, lp, l2 = actor(S2); y = RW + c["gamma"] * (1 - D) * ((l2.exp() * (qs(qt, S2, u2.tanh()) - al[1] * l2)).sum(-1) - al[0] * lp)
                x = torch.cat([S, A], -1); lq = sum(F.mse_loss(n(x).gather(-1, K[:, None])[:, 0], y) for n in q); oq.zero_grad(); lq.backward(); oq.step()
                if upd % 2 == 0:
                    q.requires_grad_(False); ua, lp, l2 = actor(S); loss = (al[0] * lp - (l2.exp() * (qs(q, S, ua.tanh()) - al[1] * l2)).sum(-1)).mean(); oa.zero_grad(); loss.backward(); oa.step(); q.requires_grad_(True)
                    hk = -(l2.exp() * l2).sum(-1).mean().detach(); lt = la[0].exp() * (-lp.mean().detach() + NA) + la[1].exp() * (hk - c["h_bal"]); ol.zero_grad(); lt.backward(); ol.step()
                with torch.no_grad(): torch._foreach_lerp_(list(qt.parameters()), list(q.parameters()), c["tau"])
                upd += 1
        o, r, d = R.recv(dict(updates=upd, imagined=nimg, temp=[round(x, 4) for x in la.exp().tolist()])); real.add(s, u.tanh(), k, r, o, d)
    torch.save(dict(world=W.state_dict(), data=[x[:real.n] for x in real.d]), R.out / "end.pt")


if __name__ == "__main__":
    arm, seed, att, mins, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]; c = CFG | json.loads(sys.argv[6] if len(sys.argv) > 6 else "{}")
    R = Run(arm, seed, att, mins, out, c); ppo(R, c) if arm == "ppo" else sac(R, c, arm == "model")
