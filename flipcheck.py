import time
from flip import *
s=FlipSim(0.8); print("heel",s.heel,"sole",s.sole,"limits",{k:tuple(np.round(v,2)) for k,v in s.lim.items()},"mass",sum(s.m.body_mass))
stand=dict(hip=-.458,knee=-.005,ankle=.453,neck=.349,head=.349)
t=time.time(); tr=[]; r=episode(s,1,lambda o,m:stand,tr); print("stand still:",{k:r[k] for k in("success","left","end_rot","max_rot")},"wall",round(time.time()-t,2)); print(tr[-1])
def fk(p):
    d=s.d; mujoco.mj_resetDataKeyframe(s.m,d,s.m.key("STAND").id)
    for k,ps in s.map:
        for _,a,sg in ps: d.qpos[a]=p[k]*sg
    mujoco.mj_forward(s.m,d); g=min(s.feet); h=[s.m.body(b).name for b in range(s.m.nbody)]
    R=d.geom_xmat[g].reshape(3,3); v=s._verts(g); c=v.mean(0)-d.qpos[:3]; com=d.subtree_com[1]-d.qpos[:3]
    I=np.zeros((3,3)); mujoco.mj_fullM
    iyy=sum(s.m.body_mass[b]*(((d.xipos[b]-d.subtree_com[1])[[0,2]])**2).sum() for b in range(1,s.m.nbody))
    return "foot fwd %.3f up %.3f heel-toe z %.3f..%.3f | com %.3f,%.3f | I~%.5f"%(c[0],c[2],v[v[:,0].argmin(),2]-d.qpos[2],v[v[:,0].argmax(),2]-d.qpos[2],com[0],com[2],iyy)
for n,ch in dict(stand={},hipp=dict(hip=.2),kneep=dict(knee=.8),kneem=dict(knee=-.8),anklep=dict(ankle=.9),neckp=dict(neck=1.),neckm=dict(neck=-1.),headp=dict(head=1.),headm=dict(head=-1.),tuckA=dict(hip=-1.5,knee=1.5,ankle=0),tuckB=dict(hip=1.5,knee=-1.5,ankle=0),tuckC=dict(hip=-1.5,knee=1.5,ankle=0,neck=1.,head=1.5)).items(): print(n,fk({**stand,**ch}))
# mat: drop the standing duck flat from 0.5 m
s.start(2); s.d.qpos[0]=-.6; s.d.qpos[2]=.5-s.sole; s.d.qvel[:]=0; zmin=9; s.s["peak_g"]=0
for _ in range(60):
    s._ctrl_step(); zmin=min(zmin,min(s._foot_minz(g) for g in s.feet))
print("drop 0.5 m: mat sinks %.3f m, peak %.0f g, tilt %.0f"%(-zmin,s.s["peak_g"],math.degrees(s.rot)))
