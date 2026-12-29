"""Videos of controllers on held-out starts. Every filmed attempt is the scored one, replayed."""

import multiprocessing as mp

import imageio_ffmpeg
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from duckbench.controllers import load_controller
from duckbench.plots import STYLE
from duckbench.results import by_run, load_scores
from duckbench.tasks import get_task

BAR, HEADER, GAP = 44, 64, 8
PAPER, INK, GREY = (246, 246, 243), (30, 30, 30), (110, 110, 110)
GOOD, BAD = (40, 145, 75), (190, 55, 45)


def font(size, weight="normal"):
    return ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight=weight)), size)


def _film(job):
    task_name, path, seed = job
    task = get_task(task_name)
    sim = task.make_sim()
    sim.model.vis.global_.offwidth, sim.model.vis.global_.offheight = 1280, 960
    return job, task.film(sim, seed, load_controller(path, task, seed))


def film(jobs, processes=5):
    """{(task name, path, seed): (frames, result)}"""
    with mp.get_context("spawn").Pool(min(processes, len(jobs))) as pool:
        return dict(pool.imap_unordered(_film, jobs))


def panel(task, size, title, note, colour, take, i, footer=""):
    width, height = size
    image = Image.new("RGB", (width, height + 2 * BAR), PAPER)
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, width, BAR], fill=colour)
    draw.text((12, BAR / 2), title, font=font(18, "bold"), fill="white", anchor="lm")
    draw.text((width - 12, BAR / 2), note, font=font(15), fill="white", anchor="rm")
    draw.text((12, height + 1.5 * BAR), footer, font=font(16, "bold"), fill=INK, anchor="lm")
    if take is None:
        draw.text((width / 2, BAR + height / 2), "Not trained this far", font=font(22), fill=GREY, anchor="mm")
        return image
    frames, result = take
    frame = frames[min(i, len(frames) - 1)]
    image.paste(Image.fromarray(frame.image), (0, BAR))
    text = task.outcome(result) if frame.done else frame.caption
    fill = INK if not frame.done else GOOD if result["success"] else BAD
    draw.rectangle([0, BAR + height - 34, draw.textlength(text, font=font(17, "bold")) + 24, BAR + height], fill=fill)
    draw.text((12, BAR + height - 17), text, font=font(17, "bold"), fill="white", anchor="lm")
    return image


def write_video(out, task, scenes):
    """scenes: [(heading, [panel arguments without the frame number])], two panels to a row."""
    width, height = task.film_size
    rows = (max(len(panels) for _, panels in scenes) + 1) // 2
    columns = min(2, max(len(panels) for _, panels in scenes))
    size = (columns * width + (columns - 1) * GAP, HEADER + rows * (height + 2 * BAR + GAP))
    video = imageio_ffmpeg.write_frames(str(out), size, fps=task.film_fps, codec="libx264", quality=6, macro_block_size=8)
    video.send(None)
    for heading, panels in scenes:
        takes = [p["take"] for p in panels if p["take"]]
        longest = max((frames for frames, _ in takes), key=len)
        for i in range(len(longest) + task.film_fps):  # hold the ending for a second
            image = Image.new("RGB", size, "white")
            draw = ImageDraw.Draw(image)
            draw.text((14, HEADER / 2), heading, font=font(26, "bold"), fill=INK, anchor="lm")
            draw.text((size[0] - 14, HEADER / 2), longest[min(i, len(longest) - 1)].speed, font=font(17), fill=GREY, anchor="rm")
            for k, arguments in enumerate(panels):
                image.paste(
                    panel(task, task.film_size, i=i, **arguments),
                    (k % 2 * (width + GAP), HEADER + k // 2 * (height + 2 * BAR + GAP)),
                )
            video.send(np.asarray(image).tobytes())
    video.close()


def middle_run(task, scores, runs):
    """The run whose last version scored in the middle, the lower of two: nothing hand-picked."""
    ranked = sorted(runs, key=lambda r: task.metrics[0].value(scores[runs[r][max(runs[r])]]))
    return runs[ranked[(len(ranked) - 1) // 2]]


def film_progress(task, arms, steps, out):
    """Each arm's middle run on the first held-out start, after more and more practice."""
    scores, seed = load_scores(task.name), task.eval_seeds[0]
    runs = {arm: middle_run(task, scores, by_run(scores)[arm]) for arm in arms}
    shown = {}
    for step in steps:
        for arm in arms:
            version = runs[arm][max(n for n in runs[arm] if n <= step)]
            behind = not arm.startswith("claude-") and version.attempts < 0.3 * step and version.attempts == max(runs[arm])
            shown[step, arm] = None if behind else version
    takes = film(sorted({(task.name, str(v.path), seed) for v in shown.values() if v}))
    scenes = []
    for step in steps:
        panels = []
        for arm in arms:
            title, colour, _ = STYLE[arm]
            version = shown[step, arm]
            if version is None:
                panels.append(dict(title=title, note="", colour=colour, take=None))
                continue
            take = takes[task.name, str(version.path), seed]
            scored = next(e for e in scores[version] if e["seed"] == seed and e["repeat"] == 0)
            if take[1]["success"] != scored["success"]:
                raise RuntimeError(f"{version} does not replay as scored")
            rate = task.metrics[0].value(scores[version])
            panels.append(
                dict(
                    title=title,
                    note=f"{version.attempts:,} attempts",
                    colour=colour,
                    take=take,
                    footer=f"{task.metrics[0].title}: {rate:.0f}% of {len(task.eval_seeds)} unseen starts",
                )
            )
        scenes.append((f"With up to {step:,} practice attempts", panels))
    write_video(out, task, scenes)


def film_files(task, paths, seeds, out):
    """Any controllers side by side, one start after another."""
    takes = film([(task.name, str(path), seed) for seed in seeds for path in paths])
    colours = [colour for _, colour, _ in STYLE.values()]
    scenes = [
        (
            f"{task.title}: start {seed}",
            [
                dict(
                    title="/".join(path.parts[-3:]),
                    note="",
                    colour=colours[k % len(colours)],
                    take=takes[task.name, str(path), seed],
                )
                for k, path in enumerate(paths)
            ],
        )
        for seed in seeds
    ]
    write_video(out, task, scenes)
