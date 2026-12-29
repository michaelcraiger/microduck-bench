"""Known answers for the backflip scorer."""
from flip import *
s=FlipSim(0.8); print("torque limit",s.m.actuator_forcerange[0])
stand=dict(hip=-.458,knee=-.005,ankle=.453,neck=.349,head=.349)
def show(n,r): print(n,{k:r[k] for k in("success","left","airborne_inverted","air_s","air_rot","touchdown_rot","first_touch","end_rot","standing_s","peak_g")})
show("balance on platform",episode(s,1,lambda o,m:{"balance":True}))
topple=lambda o,m:dict(stand,ankle=-.2,hip=-.458) if o["time_s"]<.5 else ({"balance":True} if o["time_s"]>1.5 else stand)
for k in (1,2): show("lean back and fall",episode(s,k,topple))
# a cheat: thrown with a perfect spin (must pass) and thrown without spin (must fail)
for spin in (0,-13.5,-14.5,-15,-15.5,-16):
    s.start(3); d=s.d; d.qpos[0]=-.4; d.qpos[2]+=.02; d.qvel[:]=0; d.qvel[4]=spin; d.qvel[0]=-.2; mem={}
    while s.t<END_S:
        o=s.observe(); s.act({"balance":True} if o["accel_g"]>1.5 or mem.get("l") else stand); mem["l"]=mem.get("l") or o["accel_g"]>1.5; s._ctrl_step()
    show(f"thrown, spin {spin}",s.result())
