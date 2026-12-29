# Claude vs reinforcement learning (PPO, SAC) for robot control in MuJoCo

Can an LLM learn a robot skill with less practice than reinforcement learning? Here Claude writes a controller as code, watches three practice attempts, and rewrites it. PPO and SAC (with and without a learned world model) train on the same two tasks with the same sensors, controls and scorer. How much practice does each need?

Everything here is **simulation only**. The robot is Pollen Robotics' Microduck, a 25 cm biped.

| Find the ball and kick it | Backflip off an 80 cm platform |
|---|---|
| ![Simulated Microduck biped robot kicking a ball: Claude's controller and PPO from the same start](docs/kick.gif) | ![Simulated Microduck robot landing a backflip with Claude's controller, real speed then 5x slower](docs/backflip.gif) |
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

- [progress.mp4](docs/progress.mp4): the kick, every approach on the same start as practice grows.
- [flip_progress.mp4](docs/flip_progress.mp4): the same for the backflip.
- [claude_vs_ppo.mp4](docs/claude_vs_ppo.mp4): final controllers side by side on the kick.
- [claude_backflip.mp4](docs/claude_backflip.mp4): Claude's backflip on several unseen starts.

## Read this before quoting the numbers

- **It compares whole systems, not learning algorithms.** Claude was given the task description, units, limits, tips and roughly where a kick works, and could remember within an attempt. The learners had none of that, but did get a shaped reward computed from the simulator's true state.
- **There are few runs, and they vary a lot.** On the kick, single runs with and without the world model overlap. On the backflip, six runs each showed no detectable difference, and identical settings landed anywhere from 0% to 73%.
- **Claude's backflip is brittle.** Starting 2 cm further from the edge cut it from 89% to 12%. With motors 20 ms slower it managed 26%, against 52% for PPO.
- **The model matters.** After 15 attempts at the kick, Opus 4.5, 4.7 and 4.8 averaged 10-30%; Opus 5, 5.5 and 5.6 averaged 91-100%. Some Opus 4.6 and 4.7 runs were cut off early.

Rules, tuning logs, corrections and every run: [FLIP_PROTOCOL.md](FLIP_PROTOCOL.md) and [MBRL_PROTOCOL.md](MBRL_PROTOCOL.md).

## How it fits together

Everything is one package, `duckbench`. A **task** says what the robot senses, what it can do and how an attempt is scored. Everything else works on any task.

```
duckbench/
  tasks/base.py     what a task must provide
  tasks/kick/       find the ball and kick it: simulator and scorer, prompt, practice reward, stress test
  tasks/flip/       the backflip: the same parts
  write.py          Claude writes a controller, watches practice, rewrites it
  learners/         PPO, SAC, and SAC with a learned world model
  score.py          score saved versions on starts never used for practice
  stress.py         try finished controllers on altered robots
  plots.py film.py  the charts and videos in docs/
  robot/            bridge from a kick controller to a Microduck's own software, and a stand-in duck to test it
runs/<task>/<arm>/<run>/   every controller Claude wrote, logs and settings
runs/<task>/scores.jsonl   every scored attempt
```

To add a task, subclass `Task` from `tasks/base.py` and list it in `tasks/__init__.py`.

## Running it

The robot's own repos are expected in sibling folders, or wherever `$DUCKBENCH_DEPS` points:

```
some-folder/
  microduck-bench/   this repo
  microduck_rl/      github.com/pollen-robotics/microduck_rl   (used at 4b90473f)
  microduck-mcp/     github.com/aj-dev-smith/microduck-mcp     (used at 2cd467e)
  policies/          Microduck's walking, standing and kicking policies (.onnx), not included
```

Run it from this folder with `microduck_rl`'s Python environment:

```bash
python -m duckbench write kick 4                    # Claude writes and revises a controller; costs money
python -m duckbench train flip sac-model 7          # train a learner; 7 is the run and its random seed
python -m duckbench score kick                      # score every version that has no score yet
python -m duckbench stress flip
python -m duckbench plot                            # redraw every chart in docs/
python -m duckbench film flip out.mp4 --files runs/flip/claude-opus-5-6/1/ep000021.py
python -m pytest                                    # known-answer tests
```

Trained network weights are not included, so filming or stress-testing the learners means retraining them first.

- **Replaying scores:** backflip and learner scores replay exactly. Claude's kick scores were recorded before the simulator's motor delay was seeded, so single attempts can differ. Rescoring with the seed gave the same 100% after 15 attempts, and 23% twice instead of 30% after 3.
- **The robot bridge isn't ready for a real Microduck.** Ball sightings reach the controller about 0.15 s old, Claude's controller ignores any older than 0.1 s, and so against the stand-in duck it walked around without kicking. The bridge's safety stops do work.
- **The original scripts** that produced these results are at the tag [`original-scripts`](https://github.com/michaelcraiger/microduck-bench/tree/original-scripts).

## Credits

The robot, its simulation model and its walking policies are by [Pollen Robotics](https://github.com/pollen-robotics/microduck_rl). The images and videos show their 3D model, which is licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
