"""Known-answer checks for mbrl.py."""
import math, torch, numpy as np
from mbrl import *
torch.manual_seed(0)
# derived inputs must equal ppo.vec's
o = dict(ball_visible=True, ball_forward_m=.4, ball_left_m=-.2, ball_age_s=.6, ball_speed_mps=None, head_down=.3, time_s=12.)
v = torch.from_numpy(vec(o, (.1, .2)))[None]; w = v.clone(); w[:, 4:7] = 0; assert torch.allclose(derive(w), v, atol=1e-6)
# action density: integrates to ~1 over the squashed range
net = Actor(); s = v.expand(200_000, -1)
with torch.no_grad(): u, lp, lk = net(s)
a = u.tanh(); inside = (a.abs() < .5).all(-1); assert abs(float((inside / lp.exp()).mean()) - 1.0) < .05, float((inside / lp.exp()).mean())
# the world model must recover a made-up world: ball moves by -a/10, kick wins if ball is close
W = World(5); opt = torch.optim.AdamW(W.parameters(), 1e-3); N = 20000
S = torch.rand(N, NOBS); S[:, 0] = 1; S[:, 1] = 1; derive(S); A = torch.rand(N, 3) * 2 - 1; K = torch.randint(3, (N,)); S2 = S.clone(); S2[:, 2:4] -= A[:, :2] / 10; derive(S2)
D = ((K > 0) & (S[:, 2] < .3)).float(); R = torch.where(D > 0, 9.99, -A[:, 0] / 10); W.sd.copy_(W.target(S, S2, R)[D < .5].std(0).clamp(min=1e-2))
for i in range(1200):
    ix = torch.randint(N, (5, 256)); opt.zero_grad(); W.loss(*(x[ix] for x in (S, A, K, R, S2, D))).backward(); opt.step()
n, r, s2, d = W.step(S[:5000], A[:5000], K[:5000]); e = (s2[:, 2:4] - S2[:n, 2:4])[D[:n] < .5].abs().mean(); T = D[:n] > .5; hit, false = d[T].mean(), d[~T].mean()
print(f"ball error / true move {e / (A[:, :2].abs().mean() / 10):.3f}, wins caught {hit:.2f}, false wins {false:.3f}")
assert e < .2 * A[:, :2].abs().mean() / 10 and hit > .8 and false < .06
print("checks pass")
