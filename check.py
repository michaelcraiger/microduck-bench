import math, numpy as np, time
from bench import *
s = BenchSim(camera=True)
# 1. does an honest kick connect, and from where?
for foot, sg in (("right", -1), ("left", 1)):
    for f in (.06, .08, .10, .12):
        row = []
        for l in (.02, .042, .065):
            s.start(1); a = s.policy.ball_qpos_adr
            with quiet():
                for _ in range(50): s.tick()
                x, y, yw = s.pose(); g = l * sg
                s.data.qpos[a:a+2] = x+math.cos(yw)*f-math.sin(yw)*g, y+math.sin(yw)*f+math.cos(yw)*g
                s.data.qvel[s.policy.ball_qvel_adr:s.policy.ball_qvel_adr+6] = 0
                mujoco.mj_forward(s.model, s.data)
                s.act(kick=foot)
                b0 = s.ball(); m = 0
                for _ in range(160): s.tick(); m = max(m, np.linalg.norm(s.ball()[:2]-b0[:2]))
            row.append("%.2f" % m)
        print(foot, "forward", f, "side .02/.042/.065 -> ball moved", row)
# 2. geometric camera vs the rendered one, same states
vis = [0,0,0,0]; err = []
for seed in range(12):
    s.camera = True; s.start(seed)
    with quiet():
        for i in range(250):
            if i % 10 == 0: s.act(vx=.2, wz=1.2 if seed % 2 else -1.2, head_down=.5*(i//50 % 2))
            s.tick()
            if i % 10 == 9:
                r = dict(s._ball_seen); tr = list(s._ball_track); s._geometric_ball(); g = dict(s._ball_seen)
                s._ball_seen = r; s._ball_track.clear(); s._ball_track.extend(tr)
                vis[2*r["visible"]+g["visible"]] += 1
                if r["visible"] and g["visible"]:
                    x,y,w = s.pose(); b = s.ball(); dx,dy=b[0]-x,b[1]-y
                    tf,tl = math.cos(w)*dx+math.sin(w)*dy, -math.sin(w)*dx+math.cos(w)*dy
                    err.append((math.hypot(tf,tl), r["est_forward_m"]-tf, r["est_left_m"]-tl))
print("neither/geo only/camera only/both", vis); e = np.array(err)
for lo, hi in ((0,.2),(.2,.5),(.5,1.5)):
    m = e[(e[:,0]>=lo)&(e[:,0]<hi)]
    if len(m): print(f"true dist {lo}-{hi}: n={len(m)} camera error fwd {m[:,1].mean():+.3f}±{m[:,1].std():.3f} left {m[:,2].mean():+.3f}±{m[:,2].std():.3f}")
# 3. scorer sanity: doing nothing fails; blind kick scores no kick
for name, c in (("nothing", lambda o, m: {}), ("blind kick", lambda o, m: dict(kick="right"))):
    print(name, episode(s, 3, c))
