"""python -m duckbench <command> <task> ...

Everything reads and writes runs/<task>/<arm>/<run>/, so the usual order is write or train, score, then plot or film.
"""

import argparse
import json
from pathlib import Path

from duckbench.tasks import TASKS, get_task


def main():
    parser = argparse.ArgumentParser(prog="duckbench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, text):
        sub = commands.add_parser(name, help=text, description=text)
        if name != "plot":
            sub.add_argument("task", choices=TASKS)
        return sub

    sub = command("write", "Claude writes a controller, watches practice and revises it. Costs money.")
    sub.add_argument("run", type=int)
    sub.add_argument("--model", default="claude-opus-5-6")
    sub.add_argument("--rounds", type=int, default=6, help="3 practice attempts each")

    sub = command("train", "Train PPO, SAC, or SAC with a learned world model.")
    sub.add_argument("algorithm", choices=["ppo", "sac", "sac-model"])
    sub.add_argument("run", type=int, help="also the random seed")
    sub.add_argument("--attempts", type=int, default=1000)
    sub.add_argument("--minutes", type=float, default=60)
    sub.add_argument("--set", type=json.loads, default={}, metavar="JSON", help="settings to change, e.g. '{\"batch\": 128}'")
    sub.add_argument("--arm", help="folder name for a run with changed settings")

    sub = command("score", "Score every saved version that has no score yet, on held-out starts.")
    sub.add_argument("--arms", nargs="+")
    sub.add_argument("--repeats", type=int, default=1, help="passes over the starts, each with fresh noise")
    sub.add_argument("--processes", type=int, default=5)

    sub = command("stress", "Finished controllers on robots that differ from the one practised on.")
    sub.add_argument("--arms", nargs="+", default=["claude-opus-5-6", "ppo"])
    sub.add_argument("--processes", type=int, default=6)

    command("plot", "Redraw every chart in docs/ from the saved scores.")

    sub = command("film", "Film progress with practice, or any controllers side by side.")
    sub.add_argument("out", type=Path)
    sub.add_argument("--arms", nargs="+", default=["claude-opus-5-6", "ppo", "sac-model", "sac"])
    sub.add_argument("--steps", nargs="+", type=int, default=[0, 3, 21, 100, 1000, 12000])
    sub.add_argument("--files", nargs="+", type=Path, help="controllers (.py, .pt or .toml) to film instead")
    sub.add_argument("--starts", type=int, default=3, help="how many held-out starts, with --files")

    args = parser.parse_args()
    if args.command == "plot":
        from duckbench.plots import draw_all

        return draw_all()
    task = get_task(args.task)
    if args.command == "write":
        from duckbench.write import write

        write(task, args.model, args.run, args.rounds)
    elif args.command == "train":
        from duckbench.learners.train import train

        if args.set and not args.arm:
            parser.error("name the changed settings with --arm, so they do not mix with the default runs")
        train(task, args.algorithm, args.run, args.attempts, args.minutes, args.arm, args.set)
    elif args.command == "score":
        from duckbench.score import score

        score(task, args.arms, args.processes, args.repeats)
    elif args.command == "stress":
        from duckbench.stress import stress

        stress(task, args.arms, args.processes)
    elif args.files:
        from duckbench.film import film_files

        film_files(task, args.files, task.eval_seeds[: args.starts], args.out)
    else:
        from duckbench.film import film_progress

        film_progress(task, args.arms, args.steps, args.out)


if __name__ == "__main__":
    main()
