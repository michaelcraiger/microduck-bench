import sys, torch, glob, numpy as np
from ppo import *
from bench import *
s=BenchSim(False)
for run in (1,2,3):
    p=sorted(glob.glob(f"runs/ppo{run}/ep*.pt"))[-1]; net=Net(); net.load_state_dict(torch.load(p)); mx=[]; near=[]; pk=[]; reasons=[]
    for seed in range(20,26):
        s.start(seed); prev=np.zeros(2)
        with quiet():
            while not s.score["done"] and s.sim_time<60:
                with torch.no_grad(): o=net.pi(torch.from_numpy(vec(s.observe(),prev)))
                a=o[:3]+net.logstd.exp()*torch.randn(3); q=o[3:].softmax(-1); k=int(torch.multinomial(q,1)); prev=np.tanh(a[:2].detach().numpy())
                x,y,w=s.pose(); b=s.ball(); d=math.hypot(b[0]-x,b[1]-y); near.append(d); pk.append(float(1-q[0])*(1 if d<.15 else np.nan))
                s.act(**command(a.detach().numpy(),k))
                for _ in range(10): s.tick()
        reasons.append((s.score["reason"],s.score["kicks"]))
    print(run,p[-11:],"std",net.logstd.exp().detach().numpy().round(2),"closest %.2f median dist %.2f"%(min(near),np.median(near)),"P(kick) when <15cm",np.nanmean(pk).round(4) if np.isfinite(pk).any() else "never near",reasons)
