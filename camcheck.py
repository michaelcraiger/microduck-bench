"""Geometric camera vs the rendered detector on the same states."""
import sys
from bench import *
s = BenchSim(camera=True); vis=[0]*4; R=[]; G=[]; D=[]
for seed in range(int(sys.argv[1]), int(sys.argv[1])+14):
    s.camera=True; s.start(seed)
    with quiet():
        for i in range(300):
            if i%10==0: s.act(vx=.25, wz=1.2 if seed%2 else -1.2, head_down=.5*(i//50%2))
            s.tick()
            if i%10==9:
                r=dict(s._ball_seen); tr=list(s._ball_track); s._geometric_ball(); g=dict(s._ball_seen)
                s._ball_seen=r; s._ball_track.clear(); s._ball_track.extend(tr); vis[2*r["visible"]+g["visible"]]+=1
                if r["visible"] and g["visible"]:
                    x,y,w=s.pose(); b=s.ball(); dx,dy=b[0]-x,b[1]-y
                    t=np.array([math.cos(w)*dx+math.sin(w)*dy,-math.sin(w)*dx+math.cos(w)*dy])
                    D.append(np.linalg.norm(t)); R.append(np.array([r["est_forward_m"],r["est_left_m"]])-t); G.append(np.array([g["est_forward_m"],g["est_left_m"]])-t)
print("neither/geo/cam/both",vis); R,G,D=map(np.array,(R,G,D))
q=lambda a: np.round(np.percentile(a,[10,50,90]),3)
for lo,hi in((0,.25),(.25,.5),(.5,2)):
    m=(D>=lo)&(D<hi)
    if m.sum()>3: print(lo,hi,"n",m.sum(),"| forward error p10/50/90 camera",q(R[m,0]),"stand-in",q(G[m,0]))
