# Backflip off an 80 cm platform: Claude against the learners (rules fixed before the runs, 2026-12-28)

Task, simulator and strict scorer: duckbench/tasks/flip/sim.py, unchanged. Unseen starts 20,000-20,029, used once per saved version after freezing.
Arms
- **Claude Opus 5.6 writes code**: the existing 80 cm runs (2 runs, 8 versions each, 3 practice attempts per version). No new calls.
- **PPO**, **SAC + world model** (one-step imagined data, as in the kick), **twin** (same SAC, imagination off).
Same for all: the 9 sensor readings, 5 joint targets within +-2.5 rad, the "balance" switch, start randomness, 5 s limit.
Learners also see their own last 5 targets (Claude can remember them). They have no other memory.
Not the same, and stated in the report: Claude was given robot geometry and tips on how a flip could work; the learners get a
shaped reward computed from the simulator (rotation progress, clean inversion, feet-first landing, standing, success).
An attempt ends early for the learners once success is impossible (first mat contact not a foot, or upside down on the platform). It still counts as one attempt.
Budget: SAC arms 1,000 attempts (saved at 0,10,30,100,300,1000); PPO as many as fit in about 40 min (also saved at 3000,10000,30000,...). 3 seeds.
Tuning: development seeds 101+ only, the same number of tuning runs for each arm, all listed below. Then frozen.

Tuning log
- 3 smoke tests under a minute. Environment check: Claude's landed flips earn about 29 points through the learners' environment, standing still 0.
- Round 1, seed 101, two settings per arm: PPO default / more exploration and faster learning; model and twin with 4 or 1 updates per step.
- Round 1 result: PPO default reached 55% training success at 3,000 attempts. Model (4 and 1 updates) and twin (1 update) had 0% at 300 attempts.
  The other two runs crashed at startup (six processes rewriting one scene file at once; fixed). Round 1 is not used to choose settings.
- Round 2, seeds 102 and 103, every arm gets 2 settings x 2 seeds: SAC arms 4 or 1 updates per step, 1,000 attempts; PPO default or
  (ent 0.01, lr 0.001), 3,000 attempts. Rule set before seeing it: per arm, keep the setting with the higher mean training success at the end
  (last 100 attempts, two seeds); if both are under 5%, the higher share of feet-first landings. Each SAC arm may keep its own setting; if
  they differ, the twin's best and the model's setting without the model are both reported.
- Round 2 result (training success at the end, seeds 102/103): model 4 updates 0/.02, 1 update .76/.47; twin 4 updates .32/.16, 1 update .26/.05;
  PPO default 0/0, (ent .01, lr .001) .38/.60.
- Scorer fix before freezing: each start now gets its own action-noise seed for the stochastic policies (they had shared one sequence).
- FROZEN: model 1 update; PPO ent .01, lr .001; twin 4 updates (its best) AND twin 1 update (the model's setting without the model).
- Scoring for the report: 90 unseen starts, 20,000-20,089 (the planned 30 plus 60 more, as scoring is quick), for every arm including Claude's saved versions.
  Also reported: "clean" landings, where nothing but the feet ever touches the mat.
Final runs: seeds 1, 2, 3, runs/flip/{sac-model,sac,sac-1-update,ppo}/{1,2,3} (called model, twin, twin1 and ppo here).
- Final runs 1-3 scored (90 unseen starts, landed at 1,000 attempts): model 0/23/0, twin (4 updates) 20/28/57, twin (1 update) 20/29/0. PPO at ~11,000: 54/68/66.
  The tuning advantage of the model (seeds 102/103) did not repeat. Spread between seeds is as large as any gap between the SAC arms.
- EXTENSION, decided AFTER seeing those scores, so declared as such: seeds 4, 5, 6 for all three SAC arms, same frozen settings and code.
  All six seeds are reported together; no further seeds will be added whatever they show.

## Stress test of the finished versions (duckbench stress flip, 60 starts per run per change; 90 for random ducks)
Landed, Claude (2 runs) / PPO (3 runs): as trained 89/64; 10% lighter 79/63; 10% heavier 92/64; 20% heavier 67/55; head 20% heavier 46/36; battery -0.5 V 91/61, -1 V 83/64;
grip -30% 95/72, -50% 97/72; motors +10 ms 72/56, +20 ms 26/52; tilt sensor +5 deg 61/68, -5 deg 95/66; joint sensors +0.05 rad 96/66; start 2 cm further from the edge 12/68;
platform -5 cm 92/74, +5 cm 49/56; random mix x1 72/66; random mix x2 43/58.
Repeatability: 57 of 60 unaltered starts reproduce the original score exactly. The other 3 also vary between plain, unaltered simulators, so it is not one altered duck affecting the next.
The mix ranges are guesses, not measurements of real ducks.

## Final result, all six SAC seeds (landed at 1,000 attempts, % of 90 starts)
Model 0/26/0/51/68/62, mean 34. Twin at its best setting 22/31/63/48/63/23, mean 42. Twin at the model's setting 22/32/0/3/71/13, mean 24.
Permutation tests on the run means: model against twin best p = 0.62, against twin same setting p = 0.53. No detectable difference. No further seeds, as declared.
Reset fix, then every version rescored once: the motor model rewrites joint friction and damping each step and `start` had not restored them. Averages of finished versions moved by at most
1 point, single runs by at most 2. Final means at 1,000: model 35, twin best 42, twin same 24; PPO final 69; Claude 92. Old scores: runs/old_flip_scores/. The stress test was run before this fix.
