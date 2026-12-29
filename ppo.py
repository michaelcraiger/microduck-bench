"""PPO on the find-and-kick task: same sensors, actions and scorer as everyone.

Trains on the geometric camera (the rendered one is 10x slower); evaluate.py then
scores checkpoints with the rendered camera on held-out starts. The reward may use
the true ball position (training only), the policy never sees it.
    ppo.py <seed> <minutes> <outdir> [checkpoint final_epNNNNNN.pt to continue from]
"""
import json, math, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn

CKPT_AT = [0, 10, 30, 100, 300, 1000, 2000, 4000, 8000, 16000, 32000]
NOBS, WORKERS, PER = 13, 4, 6


def vec(o, prev):
    f, l = o["ball_forward_m"], o["ball_left_m"]
    known = f is not None
    f, l = (f, l) if known else (0.0, 0.0)
    b = math.atan2(l, f) if known else 0.0
    return np.array([known, o["ball_visible"], 3 * np.clip(f, -1.5, 1.5), 3 * np.clip(l, -1.5, 1.5),
                     math.hypot(f, l), math.sin(b), math.cos(b) if known else 0.0,
                     min(o["ball_age_s"] or 0, 5) / 5, min(o["ball_speed_mps"] or 0, 1), 2 * o["head_down"],
                     prev[0], prev[1], min(o["time_s"], 60) / 60], np.float32)


def command(a, k):
    a = np.tanh(a)
    return dict(vx=0.3 * a[0], wz=1.5 * a[1], head_down=0.3 * (a[2] + 1), kick=(None, "left", "right")[k])


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        mlp = lambda n: nn.Sequential(nn.Linear(NOBS, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, n))
        self.pi, self.v, self.logstd = mlp(6), mlp(1), nn.Parameter(torch.full((3,), -0.5))
        with torch.no_grad():
            self.pi[-1].weight.mul_(0.01); self.pi[-1].bias.zero_(); self.pi[-1].bias[3] = 2.5   # ~14% kicks at first

    def dist(self, x):
        o = self.pi(x)
        return torch.distributions.Normal(o[..., :3], self.logstd.exp()), torch.distributions.Categorical(logits=o[..., 3:])

    def logp(self, x, a, k):
        n, c = self.dist(x)
        return n.log_prob(a).sum(-1) + c.log_prob(k), n.entropy().sum(-1) + c.entropy()


def load_controller(path, seed=0):
    """Acts by sampling, exactly as in training: the most likely single action is
    'no kick' even beside the ball, so an argmax policy never kicks."""
    net = Net(); net.load_state_dict(torch.load(path)); torch.set_num_threads(1)
    g, std = torch.Generator().manual_seed(seed), net.logstd.exp().detach()
    def act(o, mem):
        with torch.no_grad():
            p = net.pi(torch.from_numpy(vec(o, mem.get("prev", (0, 0)))))
            a = (p[:3] + std * torch.randn(3, generator=g)).numpy()
            k = int(torch.multinomial(p[3:].softmax(-1), 1, generator=g))
        mem["prev"] = tuple(np.tanh(a[:2]))
        return command(a, k)
    return act


def worker(conn, seed0):
    from bench import DECIDE_EVERY, BenchSim, quiet
    sims = [BenchSim(camera=False) for _ in range(PER)]
    nxt = seed0
    def potential(s):
        x, y, yaw = s.pose(); b = s.ball(); dx, dy = b[0] - x, b[1] - y
        f, l = math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy
        return -5 * math.hypot(f - 0.08, abs(l) - 0.042) - 1.0 * abs(math.atan2(l, f)) / math.pi
    prev = [np.zeros(2)] * PER
    for s in sims:
        s.start(nxt); nxt += 1
    phi = [potential(s) for s in sims]
    conn.send(np.stack([vec(s.observe(), p) for s, p in zip(sims, prev)]))
    while True:
        A, K = conn.recv()
        O, R, D, info = [], [], [], []
        for i, s in enumerate(sims):
            with quiet():
                s.act(**command(A[i], int(K[i])))
                s.tick()
                n = 1
                while not s.score["done"] and (n < DECIDE_EVERY or s.policy.behavior_mode):
                    s.tick(); n += 1
            prev[i] = np.tanh(A[i][:2])
            new = potential(s); sc = s.score
            r = -0.01                                 # no charge for a missed kick: it taught 2 of 3 runs never to kick
            if sc["success"]: r += 10
            elif sc["reason"] == "fell": r -= 5
            else: r += np.clip(new - phi[i], -1, 1)
            if sc["done"]:
                info.append((sc["success"], sc["reason"]))
                s.start(nxt); nxt += 1; new = potential(s); prev[i] = np.zeros(2)
            phi[i] = new
            O.append(vec(s.observe(), prev[i])); R.append(r); D.append(sc["done"])
        conn.send((np.stack(O), np.array(R, np.float32), np.array(D, np.float32), info))


def main(seed, minutes, out, init=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed); torch.set_num_threads(1)
    ctx = mp.get_context("spawn"); pipes = []
    for w in range(WORKERS):
        a, b = ctx.Pipe(); ctx.Process(target=worker, args=(b, 1_000_000 * (10 * seed + w + 1) + (500_000 if init else 0)), daemon=True).start(); pipes.append(a)
    obs = torch.from_numpy(np.concatenate([p.recv() for p in pipes]))
    N, T, G, L = len(obs), 64, 0.99, 0.95
    net = Net(); opt = torch.optim.Adam(net.parameters(), 3e-4, eps=1e-5)
    eps = steps = 0; recent = []
    if init:                                          # weights only: Adam's moments restart
        net.load_state_dict(torch.load(init)); eps = int(Path(init).stem[-6:])
    todo = [c for c in CKPT_AT if c >= eps]; log = open(out / "log.jsonl", "a" if init else "w"); t0 = time.time()
    def save():
        while todo and eps >= todo[0]:
            torch.save(net.state_dict(), out / f"ep{todo.pop(0):06d}.pt")
            (out / f"at.json").write_text(json.dumps({"episodes": eps}))
    save()
    while time.time() - t0 < 60 * minutes:
        B = []
        for _ in range(T):
            with torch.no_grad():
                n, c = net.dist(obs); a, k = n.sample(), c.sample()
                lp = n.log_prob(a).sum(-1) + c.log_prob(k); v = net.v(obs)[:, 0]
            for w, p in enumerate(pipes):
                p.send((a[w * PER:(w + 1) * PER].numpy(), k[w * PER:(w + 1) * PER].numpy()))
            got = [p.recv() for p in pipes]
            o2, r, d = (torch.from_numpy(np.concatenate([g[j] for g in got])) for j in range(3))
            for g in got:
                eps += len(g[3]); recent += g[3]
            B.append((obs, a, k, lp, v, r, d)); obs = o2; steps += N
        O, A, K, LP, V, R, D = (torch.stack(x) for x in zip(*B))
        with torch.no_grad():
            nv = net.v(obs)[:, 0]
        adv = torch.zeros_like(R); g = torch.zeros(N)
        for t in reversed(range(T)):
            g = R[t] + G * nv * (1 - D[t]) - V[t] + G * L * (1 - D[t]) * g; adv[t] = g; nv = V[t]
        ret = adv + V; f = lambda x: x.reshape(T * N, *x.shape[2:])
        O, A, K, LP, adv, ret = map(f, (O, A, K, LP, adv, ret))
        for _ in range(8):
            for ix in torch.randperm(T * N).split(256):
                lp, ent = net.logp(O[ix], A[ix], K[ix]); ra = (lp - LP[ix]).exp()
                ad = (adv[ix] - adv[ix].mean()) / (adv[ix].std() + 1e-8)
                loss = (-torch.min(ra * ad, ra.clamp(.8, 1.2) * ad).mean() + .5 * (net.v(O[ix])[:, 0] - ret[ix]).pow(2).mean() - .005 * ent.mean())
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), .5); opt.step()
        recent = recent[-200:]
        log.write(json.dumps(dict(min=round((time.time() - t0) / 60, 2), episodes=eps, steps=steps,
                  train_success=round(sum(x[0] for x in recent) / max(1, len(recent)), 3),
                  fell=round(sum(x[1] == "fell" for x in recent) / max(1, len(recent)), 3))) + "\n"); log.flush()
        save()
    torch.save(net.state_dict(), out / f"final_ep{eps:06d}.pt")


if __name__ == "__main__":
    main(int(sys.argv[1]), float(sys.argv[2]), *sys.argv[3:])
