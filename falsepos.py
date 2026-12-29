from bench import *
from PIL import Image
s=BenchSim(True); a=s.policy.ball_qpos_adr; out=[]
for hd in (0,.3,.45,.5,.6):
    s.start(0); s.data.qpos[a:a+2]=-3,0; mujoco.mj_forward(s.model,s.data); n=0; geo=set()
    with quiet():
        for i in range(150):
            s.act(vx=.25 if i<100 else 0, head_down=hd) if i%10==0 else None
            s.tick()
            if i%10==9: n+=s._ball_seen["visible"]
    px=s._det_renderer.render().copy(); f=px.astype(int); m=(f[...,0]>100)&(f[...,0]-f[...,2]>70)&(f[...,0]-f[...,1]>40)
    ys,xs=np.nonzero(m); print("head_down",hd,"ball 3 m BEHIND: seen in",n,"/15 frames; last mask px",m.sum(), (xs.min(),xs.max(),ys.min(),ys.max()) if m.any() else "", s._ball_seen.get("est_forward_m"))
    v=px.copy(); v[m]=(255,0,255); out.append(np.concatenate([px,v],0))
Image.fromarray(np.concatenate(out,1)).save("falsepos.png")
