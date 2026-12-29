"""flipvideo.py <controller.py> <height m> <out.mp4> <seed>...  Each start: real speed, then the flip 5x slower."""
import json, sys
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from flip import *
from evaluate import load_py
W, H = 960, 720
src, h, out, seeds = sys.argv[1], float(sys.argv[2]), sys.argv[3], [int(x) for x in sys.argv[4:]]
F = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
sim = FlipSim(h); r = mujoco.Renderer(sim.m, height=H, width=W); cam = mujoco.MjvCamera()
cam.lookat[:] = (-.15, 0, h * .55); cam.distance, cam.azimuth, cam.elevation = 1.35 + .5 * h, 90, -8
v = imageio_ffmpeg.write_frames(out, (W, H), fps=40, codec="libx264", quality=8, macro_block_size=8); v.send(None); stills = []
for n, k in enumerate(seeds):
    fr, i = [], [0]
    def grab(s):
        i[0] += 1
        t = s.t + 0.005 * (i[0] % 4)
        if t > 3.2 or not (i[0] % 5 == 0 or .1 < t < 1.5): return
        r.update_scene(s.d, cam); fr.append((i[0], t, math.degrees(s.rot), r.render().copy()))
    sim.on_sub = grab; res = episode(sim, k, load_py(open(src).read())); print(k, {q: res[q] for q in ("success", "clean", "platform_other", "touched", "takeoff_rot", "touchdown_rot", "end_rot", "peak_g", "side")})
    def put(x, speed):
        im = Image.fromarray(x[3]); d = ImageDraw.Draw(im); d.rectangle([0, 0, W, 44], fill=(20, 24, 32))
        d.text((14, 9), f"Unseen start {n + 1}   {speed}   {max(x[1], 0):.2f} s   turned {x[2]:.0f}°", font=F, fill="white")
        if speed == "real speed" and x is fr[-1]:
            d.rectangle([0, H - 44, W, H], fill=(60, 170, 90) if res["success"] else (200, 60, 50)); d.text((14, H - 35), "LANDED" if res["success"] else "FAILED", font=F, fill="white")
        v.send(np.ascontiguousarray(np.asarray(im))); return im
    for x in fr:
        if x[0] % 5 == 0: put(x, "real speed")
    for _ in range(40): last = put(fr[-1], "real speed")
    for x in fr:
        if .1 < x[1] < 1.5: im = put(x, "5x slower")
    if n == 0:
        fl = [x for x in fr if .1 < x[1] < 1.5]
        pick = [min(fl, key=lambda x: abs(x[2] - g)) for g in (5, 45, 90, 130, 180, 230, 290, 350)] + [fl[-1]]
        stills = [Image.fromarray(x[3]).resize((480, 360)) for x in pick]
v.close()
o = Image.new("RGB", (1440, 1080)); [o.paste(s, (480 * (j % 3), 360 * (j // 3))) for j, s in enumerate(stills)]; o.save(out.replace(".mp4", "_stills.png"))
