"""Every approach's backflip on the same unseen start after more and more practice.  flipprogress.py <out.mp4>
Run shown = the middle one of each approach by final score (the lower of the two middle ones if even). Nothing hand-picked."""
import json, math, multiprocessing as mp, re, sys
import imageio_ffmpeg, mujoco, numpy as np
from PIL import Image, ImageDraw, ImageFont
from curves import HERE
from evaluate import load_py
from flip import FlipSim, episode
from flipplot import by
from fliprl import H as DROP, load_act
W, H, SEED, FPS, SLOW = 640, 440, 20000, 40, 4
WHO = [("claude", "Claude writes the code", "#2b2b2b"), ("ppo", "PPO", "#d9622b"), ("model", "SAC + world model", "#257de0"), ("twin", "SAC, no world model", "#0d9488")]
STEPS = [0, 3, 21, 100, 1000, 11000]
font = lambda n, b=0: ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", n, index=b)


def path(a, rep, x):
    if a == "claude": return HERE / f"runs/flip080_{rep}/v{x // 3:02d}.py"
    return next((HERE / f"runs/fr_{a}{rep}").glob("final_ep*.pt")) if x == 11000 else HERE / f"runs/fr_{a}{rep}/ep{x:06d}.pt"


def roll(p):
    s = FlipSim(DROP); s.m.vis.global_.offwidth, s.m.vis.global_.offheight = 1280, 960
    r = mujoco.Renderer(s.m, height=H, width=W); cam = mujoco.MjvCamera(); cam.lookat[:] = (-.15, 0, DROP * .55); cam.distance, cam.azimuth, cam.elevation = 1.35 + .5 * DROP, 90, -8
    fr, i = [], [0]
    def grab(q):
        i[0] += 1; t = i[0] * .005                          # physics steps of 5 ms
        flight = .1 < t < 1.6
        if t > 4.2 or i[0] % (1 if flight else 5): return   # flight at 200 frames a second, the rest at 40
        r.update_scene(q.d, cam); fr.append((r.render().copy(), t, math.degrees(q.rot)))
    s.on_sub = grab; res = episode(s, SEED, load_py(p.read_text()) if p.suffix == ".py" else load_act(str(p), seed=SEED))
    return str(p), fr, res


def panel(f, end, name, col, res, score, note):
    im = Image.new("RGB", (W, H + 84), (246, 246, 243)); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 40], fill=col); d.text((12, 9), name, font=font(21, 1), fill="white"); d.text((W - 12, 11), note, font=font(18), fill="white", anchor="ra")
    if f is None:
        d.rectangle([0, 40, W, 40 + H], fill=(222, 222, 218)); d.text((W / 2, 40 + H / 2), "Not trained past 1,000 attempts", font=font(24), fill=(110, 110, 110), anchor="mm"); return im
    im.paste(Image.fromarray(f[0]), (0, 40))
    msg, c = ((("LANDED, FEET ONLY" if res["clean"] else "LANDED, BUT MORE THAN FEET TOUCHED"), (40, 145, 75)) if res["success"] else ("FAILED", (190, 55, 45))) if end else (f"turned {abs(f[2]):.0f}°", (60, 60, 60))
    w = d.textlength(msg, font=font(20, 1)); d.rectangle([0, 6 + H, w + 24, 40 + H], fill=c); d.text((12, 12 + H), msg, font=font(20, 1), fill="white")
    d.text((12, H + 62), f"Lands {score[0]:.0f}% of 90 unseen starts, {score[1]:.0f}% cleanly", font=font(20, 1), fill=(30, 30, 30), anchor="lm"); return im


if __name__ == "__main__":
    pick = {}
    for a, *_ in WHO:
        reps = sorted(by[a], key=lambda r: by[a][r][max(by[a][r])]); rep = reps[(len(reps) - 1) // 2]; print(a, "run", rep, "of", len(reps))
        for st in STEPS:
            x = max(v for v in by[a][rep] if v <= st); pick[st, a] = None if st > 1000 and a in ("model", "twin") else (x, path(a, rep, x), by[a][rep][x])
    with mp.get_context("spawn").Pool(5) as pool: R = {p: (f, r) for p, f, r in pool.imap_unordered(roll, sorted({p[1] for p in pick.values() if p}))}
    S = {k: v for f in ("flip_all_scores.json", "flip_more_scores.json") if (HERE / "runs" / f).exists() for k, v in json.loads((HERE / "runs" / f).read_text()).items()}
    for (st, a), p in pick.items():
        if p:
            r = R[str(p[1])][1]; q = next(e for e in S[str(p[1].relative_to(HERE))] if e["seed"] == SEED); print(st, a, p[0], r["success"], r["clean"])
            assert (r["success"], r["clean"], r["peak_g"]) == (q["success"], q["clean"], q["peak_g"]), "video differs from the score"
    HD = 64; size = (2 * W + 8, HD + 2 * (H + 84) + 8); v = imageio_ffmpeg.write_frames(sys.argv[1], size, fps=FPS, codec="libx264", quality=6, macro_block_size=8); v.send(None); n = 0
    for st in STEPS:
        L = {a: R[str(pick[st, a][1])] for a, *_ in WHO if pick[st, a]}; m = max(len(f) for f, _ in L.values())
        for i in range(0, m + 60):
            t = next(iter(L.values()))[0][min(i, m - 1)][1]
            if .1 < t < 1.6 and i % (5 // SLOW): continue
            im = Image.new("RGB", size, "white"); d = ImageDraw.Draw(im)
            d.text((14, HD / 2), f"After {'about ' if st == 11000 else ''}{st:,} practice attempts", font=font(32, 1), fill=(30, 30, 30), anchor="lm")
            d.text((size[0] - 14, HD / 2), "same unseen start for all · " + ("flight in slow motion (5x)" if .1 < t < 1.6 else "real speed"), font=font(20), fill=(110, 110, 110), anchor="rm")
            for k, (a, name, col) in enumerate(WHO):
                p = pick[st, a]; f = L[a][0] if p else None
                note = "" if not p else f"{p[0]:,} attempts" + (" (done practising)" if a == "claude" and st > 21 else "")
                im.paste(panel(f and f[min(i, len(f) - 1)], i >= m - 1, name, col, p and L[a][1], p and p[2], note), ((k % 2) * (W + 8), HD + (k // 2) * (H + 92)))
            v.send(np.asarray(im).tobytes()); n += 1
            if i in (150, m + 20): im.save(f"dev/flip_{st}_{'mid' if i == 150 else 'end'}.png")
    v.close(); print("seconds", n / FPS)
