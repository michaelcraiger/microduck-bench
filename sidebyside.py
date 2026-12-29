"""Claude's last controller and a final PPO policy on the same starts, same clock.
    sidebyside.py <out.mp4> <seed> [<seed> ...]
"""
import glob, multiprocessing as mp, sys
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from bench import *
from evaluate import make

W, H, FPS = 640, 560, 25
WHO = [("Claude's controller, 15 practice attempts", "py:runs/claude1/ep000015.py"),
       ("PPO, 10,717 practice attempts", "ppo:" + max(glob.glob("runs/ppo2/final*.pt")))]


def roll(job):
    label, spec, seed = job
    s = BenchSim(camera=True); s.start(seed); ctl, mem = make(spec)["controller"], {}
    s.model.vis.global_.offwidth, s.model.vis.global_.offheight = max(W, 1280), max(H, 960)
    r = mujoco.Renderer(s.model, height=H, width=W); cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 1.45, -38, 90
    look = np.array([*(s.ball()[:2] / 2), 0.08]); out, i, after = [], 0, 0
    while after < 50 and s.sim_time < 62:
        if i % DECIDE_EVERY == 0 and not s.score["done"]:
            with quiet(): s.act(**(ctl(s.observe(), mem) or {}))
        with quiet(): s.tick()
        after += s.score["done"]
        if i % 2 == 0:
            x, y, _ = s.pose(); look[:2] += 0.04 * ((np.array([x, y]) + s.ball()[:2]) / 2 - look[:2])
            cam.lookat[:] = look; r.update_scene(s.data, cam)
            out.append((r.render().copy(), s.score["sim_s"], s.score["success"], s.score["reason"], s.score["kicks"]))
        i += 1
    return out


def font(n):
    return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", n)


def panel(fr, label):
    im = Image.fromarray(fr[0]); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 44], fill=(20, 24, 32)); d.text((14, 11), label, font=font(21), fill="white")
    t = f"{fr[1]:.1f} s"
    msg, col = (f"KICKED IT at {t}", (60, 170, 90)) if fr[2] else ((fr[3].upper(), (200, 60, 50)) if fr[3] else (t, (20, 24, 32)))
    d.rectangle([0, H - 40, W, H], fill=col); d.text((14, H - 32), f"{msg}   kicks tried: {fr[4]}", font=font(20), fill="white")
    return np.asarray(im)


if __name__ == "__main__":
    out, seeds = sys.argv[1], [int(x) for x in sys.argv[2:]]
    jobs = [(l, sp, k) for k in seeds for l, sp in WHO]
    with mp.get_context("spawn").Pool(min(6, len(jobs))) as pool: R = pool.map(roll, jobs, chunksize=1)
    v = imageio_ffmpeg.write_frames(out, (2 * W, H), fps=FPS, codec="libx264", quality=7, macro_block_size=8); v.send(None)
    for n, k in enumerate(seeds):
        a, b = R[2 * n], R[2 * n + 1]; print("start", k, "Claude", a[-1][1:], "PPO", b[-1][1:])
        for i in range(max(len(a), len(b))):
            f = np.hstack([panel(x[min(i, len(x) - 1)], w[0]) for x, w in zip((a, b), WHO)])
            v.send(np.ascontiguousarray(f))
            if i in (40, 150): Image.fromarray(f).save(f"/private/tmp/claude-501/s/031161561396/scratchpad/agent/still_{k}_{i}.png")
    v.close()
