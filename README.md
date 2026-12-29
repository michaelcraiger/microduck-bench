# Claude against reinforcement learning on a small walking robot

Claude writes a controller as code, watches three practice attempts, and rewrites it. PPO and SAC (with and without a learned world model) train on the same two tasks with the same sensors, controls and scorer. How much practice does each need?

Everything here is **simulation only**. The robot is Pollen Robotics' Microduck, a 25 cm biped.

| Find the ball and kick it | Backflip off an 80 cm platform |
|---|---|
| ![Claude's controller and PPO on the same start](docs/kick.gif) | ![Claude's backflip, real speed then 5x slower](docs/backflip.gif) |
| Claude after 15 practice attempts, PPO after 10,717. Same start, 2.5x speed. | Claude after 21 practice attempts. Real speed, then 5x slower. |

## Results

Mean success on starts never used for practice.

| Kick (3 runs each) | Practice attempts | Success | Cost per run |
|---|---|---|---|
| Claude Opus 5.6 writes code | 9 | 100% | $1.22 |
| SAC + world model | 1,000 | 52% | $0.004 |
| SAC, no world model | 1,000 | 38% | $0.003 |
| PPO | 1,000 | 33% | $0.001 |
| PPO | ~11,000 | 74% | $0.008 |

| Backflip | Runs | Practice attempts | Lands it | Only the feet touch the mat | Cost per run |
|---|---|---|---|---|---|
| Claude Opus 5.6 writes code | 2 | 21 | 92% | 54% | $2.59 |
| SAC + world model | 6 | 1,000 | 35% | 4% | $0.002 |
| SAC, no world model (its best setting) | 6 | 1,000 | 42% | 0% | $0.003 |
| PPO | 3 | 1,000 | 2% | 0% | $0.0003 |
| PPO | 3 | ~11,000 | 69% | 6% | $0.005 |

Cost is tokens at API list price plus electricity at an assumed $0.30 per kWh. It leaves out hardware, tuning runs and the work of building the learners.

## Learning curves

**Kick: success and cost**
![Kick: success and cost against practice](docs/success_and_cost.png)

**Backflip: landings, clean landings and cost**
![Backflip: landings, clean landings and cost against practice](docs/flip_success_and_cost.png)

**Kick: every Opus version and PPO**
![Kick: every Opus version and PPO](docs/learning_curves_all.png)

**Kick: does a world model help?**
![Kick: SAC with and without a world model, and PPO](docs/mbrl_curves.png)

More: [Claude and PPO, every run](docs/learning_curves.png), [all approaches](docs/all_approaches.png), [each Opus version](docs/opus_generations.png), [kick quality](docs/kick_metrics.png), [backflip stills](docs/claude_backflip_stills.png).

## Videos

- [progress.mp4](docs/progress.mp4): the kick, every approach on the same start as practice grows. The success counts on screen predate a scoring fix, so use the tables above for numbers.
- [flip_progress.mp4](docs/flip_progress.mp4): the same for the backflip.
- [claude_vs_ppo.mp4](docs/claude_vs_ppo.mp4): final controllers side by side on the kick.
- [claude_backflip.mp4](docs/claude_backflip.mp4): Claude's backflip on several unseen starts.

## Read this before quoting the numbers

- **It compares whole systems, not learning algorithms.** Claude was given the task description, units, limits, tips and roughly where a kick works, and could remember within an attempt. The learners had none of that, but did get a shaped reward computed from the simulator's true state.
- **There are few runs, and they vary a lot.** On the kick, single runs with and without the world model overlap. On the backflip, six runs each showed no detectable difference, and identical settings landed anywhere from 0% to 73%.
- **Claude's backflip is brittle.** Starting 2 cm further from the edge cut it from 89% to 12%. With motors 20 ms slower it managed 26%, against 52% for PPO.
- **The model matters.** After 15 attempts at the kick, Opus 4.5, 4.7 and 4.8 averaged 10-30%; Opus 5, 5.5 and 5.6 averaged 91-100%. Some Opus 4.6 and 4.7 runs were cut off early.

Rules, tuning logs, corrections and every run: [FLIP_PROTOCOL.md](FLIP_PROTOCOL.md) and [MBRL_PROTOCOL.md](MBRL_PROTOCOL.md).

## Running it

The code expects its dependencies in sibling folders:

```
some-folder/
  microduck-bench/   this repo
  microduck_rl/      github.com/pollen-robotics/microduck_rl   (used at 4b90473f)
  microduck-mcp/     github.com/aj-dev-smith/microduck-mcp     (used at 2cd467e)
  policies/          Microduck's walking, standing and kicking policies (.onnx), not included
```

Run it with `microduck_rl`'s Python environment. For the backflip, link the robot model first:

```bash
cd flip_model && ln -s ../../microduck_rl/src/mjlab_microduck/robot/microduck/* .
```

- `bench.py`, `evaluate.py`: the kick task and its scorer. `flip.py`: the backflip and its scorer.
- `claude_arm.py`, `flip_claude.py`: the loops where Claude writes and revises code. They call the `claude` command and cost money.
- `ppo.py`, `mbrl.py`, `fliprl.py`: the learners.
- `runs/`: every score, plus each controller Claude wrote. Trained network weights are not included, so scripts that replay the learners need them retrained.
- The charts redraw from `runs/` with only matplotlib and numpy, for example `python costplot.py`.

## Credits

The robot, its simulation model and its walking policies are by [Pollen Robotics](https://github.com/pollen-robotics/microduck_rl). The images and videos show their 3D model, which is licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
