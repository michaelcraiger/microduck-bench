"""SAC on the kick task, with or without imagined practice from a learned model (see MBRL_PROTOCOL.md).

    mbrl.py <seed> <model|twin> <attempts> <outdir>
Real practice comes from ppo.worker, so inputs, actions, reward, camera and starts are PPO's own.
"""
import json, math, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from ppo import NOBS, PER, command, vec, worker

CKPT_AT = [0, 10, 30, 100, 300, 1000]
CFG = dict(utd=4, batch=256, gamma=0.99, tau=0.005, lr=3e-4, warm=1500, h_kick=0.25,      # shared by both arms
           real=0.5, horizon=1, every=250, starts=2000, keep=20, ens=5)                    # the model's own
NA = 3


def mlp(i, o, h=256):
    return nn.Sequential(nn.Linear(i, h), nn.LayerNorm(h), nn.ReLU(), nn.Linear(h, h), nn.LayerNorm(h), nn.ReLU(), nn.Linear(h, o))


class Actor(nn.Module):
    def __init__(self):
        super().__init__(); self.net = mlp(NOBS, 9)
        with torch.no_grad(): self.net[-1].weight.mul_(.01); self.net[-1].bias.zero_(); self.net[-1].bias[6] = 2.5     # ~14% kicks at first, as PPO

    def forward(self, s, gen=None):
        o = self.net(s); mu, ls, lk = o[..., :3], o[..., 3:6].clamp(-5, 1), o[..., 6:].log_softmax(-1)
        e = torch.randn(mu.shape, generator=gen); u = mu + ls.exp() * e
        lp = (-.5 * e ** 2 - ls - .5 * math.log(2 * math.pi) - 2 * (math.log(2) - u - F.softplus(-2 * u))).sum(-1)
        return u, lp, lk


class EnsLinear(nn.Module):
    def __init__(self, e, i, o):
        super().__init__(); self.w = nn.Parameter(torch.randn(e, i, o) / math.sqrt(i)); self.b = nn.Parameter(torch.zeros(e, 1, o))
    def forward(self, x): return torch.baddbmm(self.b, x, self.w)


class World(nn.Module):
    """Predicts what the 13 inputs, reward and end-of-attempt will be one decision later.
    Learned: ball seen/known, ball position change, sighting age, ball speed, head, clock, reward, kick success, end.
    Everything else in the inputs is arithmetic on those (same formulas as ppo.vec)."""
    IDX = [2, 3, 7, 8, 9, 12]                                # continuous inputs it predicts, as changes
    def __init__(self, e):
        super().__init__(); self.e = e
        self.l = nn.ModuleList([EnsLinear(e, NOBS + 6, 200), EnsLinear(e, 200, 200), EnsLinear(e, 200, 2 * 7 + 4)])
        self.register_buffer("sd", torch.ones(7))

    def forward(self, s, a, k):
        x = torch.cat([s, a, F.one_hot(k, 3).float()], -1)
        for l in self.l[:-1]: x = F.silu(l(x))
        o = self.l[-1](x); return o[..., :7], o[..., 7:14].clamp(-3, 2), o[..., 14:]

    def target(self, s, s2, r):
        return torch.cat([(s2 - s)[..., self.IDX], r[..., None]], -1)

    def loss(self, s, a, k, r, s2, d):
        mu, ls, lg = self(s, a, k); y = self.target(s, s2, r) / self.sd
        win = (r > 5).float(); live = 1 - d                  # after an end the "next" inputs belong to a new attempt
        w = torch.cat([live[..., None].expand(*live.shape, 6), (1 - win)[..., None]], -1)
        nll = (w * (.5 * ((y - mu) / ls.exp()) ** 2 + ls)).sum(-1).mean()
        bce = lambda i, t, m: (F.binary_cross_entropy_with_logits(lg[..., i], t, reduction="none") * m).mean()
        return nll + bce(0, s2[..., 0], live) + bce(1, s2[..., 1], live) + bce(2, win, torch.ones_like(d)) + bce(3, d, 1 - win)

    @torch.no_grad()
    def step(self, s, a, k):
        n = len(s) // self.e * self.e; s, a, k = s[:n], a[:n], k[:n]; f = lambda x: x.reshape(self.e, -1, *x.shape[1:])
        mu, ls, lg = (x.flatten(0, 1) for x in self(f(s), f(a), f(k)))         # each row uses one member
        y = (mu + ls.exp() * torch.randn_like(mu)) * self.sd; b = torch.rand_like(lg) < lg.sigmoid()
        s2 = torch.zeros_like(s); s2[:, self.IDX] = s[:, self.IDX] + y[:, :6]
        known = ((s[:, 0] > .5) | b[:, 0]).float(); s2[:, 0] = known; s2[:, 1] = known * b[:, 1]
        s2[:, 2:4] = s2[:, 2:4].clamp(-4.5, 4.5) * known[:, None]; s2[:, 7] = s2[:, 7].clamp(0, 1); s2[:, 8] = s2[:, 8].clamp(0, 1)
        s2[:, 9] = s2[:, 9].clamp(0, 1.2); s2[:, 12] = s2[:, 12].clamp(0, 1); derive(s2); s2[:, 10:12] = a[:, :2]
        win = b[:, 2]; r = torch.where(win, torch.full_like(y[:, 6], 9.99), (mu[:, 6] * self.sd[6]).clamp(-1.01, .99))
        return n, r, s2, (win | b[:, 3]).float()


def derive(s):
    f, l = s[:, 2] / 3, s[:, 3] / 3; d = torch.hypot(f, l); g = d.clamp(min=1e-6)
    s[:, 4], s[:, 5], s[:, 6] = d, l / g * s[:, 0], f / g * s[:, 0]; return s


class Buf:
    def __init__(self, n): self.d = [torch.zeros(n, NOBS), torch.zeros(n, NA), torch.zeros(n, dtype=torch.long), torch.zeros(n), torch.zeros(n, NOBS), torch.zeros(n)]; self.n, self.i, self.cap = 0, 0, n
    def add(self, *x):
        ix = (self.i + torch.arange(len(x[0]))) % self.cap
        for d, v in zip(self.d, x): d[ix] = v
        self.i = (self.i + len(ix)) % self.cap; self.n = min(self.cap, self.n + len(ix))
    def sample(self, n): ix = torch.randint(self.n, (n,)); return [d[ix] for d in self.d]


def load_controller(path, seed=0):
    """Samples its actions, as in training and as PPO is scored."""
    net = Actor(); net.load_state_dict(torch.load(path)); torch.set_num_threads(1); g = torch.Generator().manual_seed(seed)
    def act(o, mem):
        with torch.no_grad():
            u, _, lk = net(torch.from_numpy(vec(o, mem.get("prev", (0, 0)))), g); k = int(torch.multinomial(lk.exp(), 1, generator=g))
        mem["prev"] = tuple(np.tanh(u[:2].numpy())); return command(u.numpy(), k)
    return act


def main(seed, arm, attempts, out, **over):
    c = {**CFG, **over}; out = Path(out); out.mkdir(parents=True, exist_ok=True); torch.manual_seed(seed); torch.set_num_threads(1)
    ctx = mp.get_context("spawn"); pipe, b = ctx.Pipe(); sim = ctx.Process(target=worker, args=(b, 200_000_000 + 1_000_000 * seed), daemon=True); sim.start()
    actor, q, qt = Actor(), nn.ModuleList([mlp(NOBS + NA, 3) for _ in range(2)]), nn.ModuleList([mlp(NOBS + NA, 3) for _ in range(2)]); qt.load_state_dict(q.state_dict())
    la = torch.tensor([math.log(.1), math.log(.1)], requires_grad=True)       # temperatures: movement, kick choice
    oa, oq, ol = (torch.optim.Adam(p, c["lr"]) for p in (actor.parameters(), q.parameters(), [la]))
    real, img = Buf(400_000), Buf(c["starts"] * c["horizon"] * c["keep"]); world = World(c["ens"]); ow = torch.optim.AdamW(world.parameters(), 1e-3, weight_decay=1e-5)
    s = torch.from_numpy(pipe.recv()); eps = steps = upd = nimg = 0; recent = []; todo = [x for x in CKPT_AT if x <= attempts]; t0 = time.time(); log = open(out / "log.jsonl", "w"); err = None
    (out / "cfg.json").write_text(json.dumps(dict(c, seed=seed, arm=arm)))
    qs = lambda m, s, a: torch.stack([n(torch.cat([s, a], -1)) for n in m]).amin(0)
    while True:
        while todo and eps >= todo[0]: torch.save(actor.state_dict(), out / f"ep{todo.pop(0):06d}.pt")
        if not todo:
            sim.terminate(); torch.save(dict(world=world.state_dict(), ens=c["ens"], data=[x[:real.n] for x in real.d], imagined=nimg, updates=upd, minutes=(time.time() - t0) / 60), out / "end.pt"); break
        with torch.no_grad(): u, _, lk = actor(s); k = torch.multinomial(lk.exp(), 1)[:, 0]
        did = (u.tanh(), k); pipe.send((u.numpy(), k.numpy()))                                      # the simulator works while we learn
        if real.n >= c["warm"]:
            if arm == "model":
                for _ in range(PER):
                    B = [torch.stack(x) for x in zip(*[real.sample(c["batch"]) for _ in range(c["ens"])])]
                    ow.zero_grad(); world.loss(*B).backward(); ow.step()
                if steps // c["every"] != (steps - PER) // c["every"] and steps > 2 * c["warm"]:
                    x = real.sample(c["starts"])[0]
                    for _ in range(c["horizon"]):
                        with torch.no_grad(): uu, _, lk = actor(x); kk = torch.multinomial(lk.exp(), 1)[:, 0]
                        n, r, x2, d = world.step(x, uu.tanh(), kk); img.add(x[:n], uu[:n].tanh(), kk[:n], r, x2, d); nimg += n; x = x2[d < .5]
                        if len(x) < c["ens"]: break
            for _ in range(c["utd"] * PER):
                nr = c["batch"] if img.n == 0 else int(c["real"] * c["batch"]); B = real.sample(nr)
                if nr < c["batch"]: B = [torch.cat(x) for x in zip(B, img.sample(c["batch"] - nr))]
                S, A, K, R, S2, D = B; al = la.exp().detach()
                with torch.no_grad():
                    u2, lp, lk = actor(S2); y = R + c["gamma"] * (1 - D) * ((lk.exp() * (qs(qt, S2, u2.tanh()) - al[1] * lk)).sum(-1) - al[0] * lp)
                x = torch.cat([S, A], -1); lq = sum(F.mse_loss(n(x).gather(-1, K[:, None])[:, 0], y) for n in q); oq.zero_grad(); lq.backward(); oq.step()
                if upd % 2 == 0:
                    for p in q.parameters(): p.requires_grad_(False)
                    u, lp, lk = actor(S); la_ = (al[0] * lp - (lk.exp() * (qs(q, S, u.tanh()) - al[1] * lk)).sum(-1)).mean(); oa.zero_grad(); la_.backward(); oa.step()
                    for p in q.parameters(): p.requires_grad_(True)
                    hk = -(lk.exp() * lk).sum(-1).mean().detach(); lt = la[0].exp() * (-lp.mean().detach() + 3) + la[1].exp() * (hk - c["h_kick"]); ol.zero_grad(); lt.backward(); ol.step()
                with torch.no_grad(): torch._foreach_lerp_(list(qt.parameters()), list(q.parameters()), c["tau"])
                upd += 1
        o, r, d, info = pipe.recv(); o, r, d = map(torch.from_numpy, (o, r, d))
        if arm == "model" and real.n >= c["warm"] and steps % 600 < PER and (d < .5).any():       # error on steps it has not trained on yet
            with torch.no_grad(): mu = world(*(x.expand(c["ens"], *x.shape) for x in (s, *did)))[0].mean(0) * world.sd
            e = (mu[:, :2] - (o - s)[:, 2:4])[d < .5].abs().mean() / 3; n0 = (o - s)[:, 2:4][d < .5].abs().mean() / 3
            err = [float(e), float(n0)] if err is None else [.9 * x + .1 * float(z) for x, z in zip(err, (e, n0))]
        real.add(s, *did, r, o, d); s = o; steps += PER; eps += len(info); recent = (recent + info)[-50:]
        if arm == "model" and real.n >= c["warm"] and not world.sd.ne(1).any():
            S, _, _, R, S2, D = [x[:real.n] for x in real.d]; world.sd.copy_(world.target(S, S2, R)[D < .5].std(0).clamp(min=1e-2))
        if info and (eps % 10 < len(info)):
            log.write(json.dumps(dict(min=round((time.time() - t0) / 60, 1), episodes=eps, steps=steps, updates=upd, imagined=nimg, train_success=round(sum(x[0] for x in recent) / len(recent), 2),
                      fell=round(sum(x[1] == "fell" for x in recent) / len(recent), 2), temp=[round(float(x), 4) for x in la.exp().detach()], model_err_m=err and [round(x, 4) for x in err])) + "\n"); log.flush()


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4], **json.loads(sys.argv[5] if len(sys.argv) > 5 else "{}"))
