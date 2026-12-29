"""One video: every approach on the same unseen start after more and more practice.   progress.py <out.mp4>
Run shown = the middle of each approach's three; start = the first unseen one. Nothing hand-picked."""
import json, multiprocessing as mp, sys
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from bench import *
from curves import CACHE, key
from evaluate import make

W, H, SPEED, FPS, SEED = 640, 384, 4, 25, EVAL_SEEDS[0]
WHO = [("claude", 2, "Claude writes the code", "#2b2b2b"), ("rl_model", 2, "SAC + world model", "#257de0"),
       ("rl_twin", 1, "Same SAC, no world model", "#0d9488"), ("ppo", 2, "PPO", "#d9622b")]
STEPS = [0, 3, 10, 100, 1000, 11000]
BG, INK = (246, 246, 243), (30, 30, 30)
font = lambda n, b=0: ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", n, index=b)


def table():
    out = {}
    for s, r in json.loads(CACHE.read_text()).items():
        a, rep, x = key(s)
        if (a, rep) in [w[:2] for w in WHO]: out.setdefault(a, {})[x] = (s, r)
    return out


def roll(spec):
    s = BenchSim(camera=True); s.start(SEED); ctl, mem = make(spec)["controller"], {}
    s.model.vis.global_.offwidth, s.model.vis.global_.offheight = 1280, 960
    r = mujoco.Renderer(s.model, height=H, width=W); cam = mujoco.MjvCamera(); cam.distance, cam.elevation, cam.azimuth = 1.35, -38, 90
    look = np.array([*(s.ball()[:2] / 2), 0.06]); out, i, after = [], 0, 0
    while after < 60 and s.sim_time < 122:                  # same loop as bench.episode, so the outcome must match the scored one
        if i % DECIDE_EVERY == 0 and not s.score["done"]:
            with quiet(): s.act(**(ctl(s.observe(), mem) or {}))
        with quiet(): s.tick()
        after += s.score["done"]
        x, y, _ = s.pose(); look[:2] += 0.02 * ((np.array([x, y]) + s.ball()[:2]) / 2 - look[:2])
        if i % (2 * SPEED) == 0:
            cam.lookat[:] = look; r.update_scene(s.data, cam); out.append((r.render().copy(), dict(s.score), s.sim_time))
        i += 1
    out.append((out[-1][0], dict(s.score), s.sim_time)); return spec, out


def plain(spec):
    return spec, episode(BenchSim(camera=True), SEED, **make(spec))


def panel(fr, who, x, res, note):
    a, _, name, col = who; im = Image.new("RGB", (W, H + 92), BG); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 40], fill=col); d.text((12, 9), name, font=font(21, 1), fill="white"); d.text((W - 12, 11), note, font=font(18), fill="white", anchor="ra")
    if fr is None:
        d.rectangle([0, 40, W, 40 + H], fill=(222, 222, 218)); d.text((W / 2, 40 + H / 2), "Not trained past 1,000 attempts", font=font(24), fill=(110, 110, 110), anchor="mm"); return im
    px, sc, t = fr; im.paste(Image.fromarray(px), (0, 40))
    msg, c = (f"KICKED IT  {sc['sim_s']:.0f} s", (40, 145, 75)) if sc["success"] else ((f"{sc['reason'].upper()}  {sc['sim_s']:.0f} s", (190, 55, 45)) if sc["done"] else (f"{t:.0f} s", (60, 60, 60)))
    w = d.textlength(msg, font=font(20, 1)); d.rectangle([0, 40 + H - 34, w + 24, 40 + H], fill=c); d.text((12, 40 + H - 28), msg, font=font(20, 1), fill="white")
    y = H + 66; d.text((12, y), f"{res['success']} of 30 starts", font=font(20, 1), fill=INK, anchor="lm")
    for i in range(30):                                     # the real score, whatever this one start shows
        cx = 178 + i * 15; on = i < res["success"]; d.ellipse([cx - 5, y - 5, cx + 5, y + 5], fill=col if on else None, outline=col if on else (175, 175, 170), width=2)
    return im


if __name__ == "__main__":
    T = table(); pick = {}                                  # (step, approach) -> (attempts, spec, scored result)
    for st in STEPS:
        for a, *_ in WHO:
            x = max(v for v in T[a] if v <= st); pick[st, a] = None if st > 1000 and a.startswith("rl") else (x, *T[a][x])
    specs = sorted({p[1] for p in pick.values() if p})
    with mp.get_context("spawn").Pool(14) as pool: A, B = pool.map_async(roll, specs, chunksize=1), pool.map_async(plain, specs, chunksize=1); R, S = dict(A.get()), dict(B.get())
    for (st, a), p in pick.items():
        if p:
            e = S[p[1]]; g = R[p[1]][-1][1]
            print(st, a, p[0], g["reason"], g["sim_s"], "scored:", e["reason"], e["sim_s"]); assert g["success"] == e["success"] and g["reason"] == e["reason"], "video differs from the score"
    HD = 64; v = imageio_ffmpeg.write_frames(sys.argv[1], (2 * W + 8, HD + 2 * (H + 92) + 8), fps=FPS, codec="libx264", quality=6, macro_block_size=8); v.send(None); n = 0
    for st in STEPS:
        L = {a: R[pick[st, a][1]] for a, *_ in WHO if pick[st, a]}
        for i in range(max(map(len, L.values())) + 30):
            im = Image.new("RGB", (2 * W + 8, HD + 2 * (H + 92) + 8), "white"); d = ImageDraw.Draw(im)
            d.text((14, HD / 2), f"After {'about ' if st == 11000 else ''}{st:,} practice attempts", font=font(32, 1), fill=INK, anchor="lm")
            d.text((2 * W - 6, HD / 2), f"same unseen start for all · {SPEED}x speed", font=font(20), fill=(110, 110, 110), anchor="rm")
            for k, w in enumerate(WHO):
                p = pick[st, w[0]]; x = p[0] if p else 0
                note = "" if not p else f"{x:,} attempts" + (" (done practising)" if w[0] == "claude" and st > 15 else " (next save: 10)" if st == 3 and x == 0 else "")
                fr = L[w[0]][min(i, len(L[w[0]]) - 1)] if p else None
                im.paste(panel(fr, w, x, p and p[2], note), ((k % 2) * (W + 8), HD + (k // 2) * (H + 100)))
            v.send(np.asarray(im).tobytes()); n += 1
            if i in (40, max(map(len, L.values())) + 5): im.save(f"dev/prog_{st}_{'mid' if i == 40 else 'end'}.png")
    v.close(); print("seconds", n / FPS)
