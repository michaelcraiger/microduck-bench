# Fair model-based RL comparison: rules fixed before the runs (2026-12-28)

Question: on "find the ball and kick it", does learning a model of the world cut the practice needed?

Arms
- **MBRL**: soft actor-critic (SAC) trained on real practice plus short imagined rollouts from a learned
  probabilistic ensemble (MBPO style).
- **Twin**: the identical SAC, same code, networks, updates per practice step and settings; imagination off.
  MBRL minus twin = the effect of the model. This is the comparison that answers the question.
- **PPO**: existing 3 runs, not retrained. Context.
- **Claude**: existing runs. Context only: it was told the kick window and command limits, and can remember within an attempt.

Identical for MBRL, twin and PPO: the 13 inputs (`ppo.vec`), the actions (`ppo.command`), 5 decisions/s, the reward and
simulator code (`ppo.worker`, which uses the true ball position in the reward only), the simplified training camera,
no hints about the kick, no memory beyond the 13 inputs, actions sampled when scored.

Budget: 1,000 real practice attempts, saved at 0, 10, 30, 100, 300, 1,000 as for PPO. Imagined steps are not practice but
computing time is reported. 3 seeds per arm, all reported.
Settings: chosen on development seeds and development starts only (30,000+), changed for both arms together, and
every development run is counted in the report. Then frozen.
Score: the 30 unseen starts (10,000-10,029), realistic rendered camera, same scorer, used once after freezing.
Main result: success at 100, 300 and 1,000 attempts, MBRL against twin.

Development log (seed 101 only, judged on training success; never on the 30 test starts)
- 2 short code tests (12 and about 30 attempts per arm).
- Round 1, 300 attempts each: twin and model at the default settings; model with 1-step imagination; model with 80% real
  data; twin and model with 1 update per step instead of 4.
- Offline test of the world model on 8,856 development steps (held-out part): explains 78% of the ball's apparent motion when it is
  out of view, 20% when in view, 23% during kicks; more training did not help much. Judged a limit of the inputs, not a bug. No change.
- Round 1 result (training success, last 50 of 300 attempts): model 0.44, 1-step 0.54, 80% real 0.54, model 1 update 0.30, twin 0.26,
  twin 1 update 0.32.
- Round 2, seeds 102 and 103, 300 attempts: model (3-step), model (1-step), twin, twin with 1 update.
  Rule set before seeing it: horizon = better mean training success over attempts 200-300 across seeds 101-103. Updates per step stay
  at 4 for both arms; if the twin does better with 1, that twin is run as a third arm too, so the twin is not held back.
- Round 2 result (mean training success, attempts 200-300, seeds 101/102/103): model 3-step .49/.40/.58 = .49; model 1-step
  .55/.64/.56 = .58; twin .12/.08/.32 = .18; twin with 1 update .15/.25/.06 = .16.
- FROZEN 2026-12-28: 1-step imagination, 4 updates per step for both arms. By the rule, no third arm.
  Development total: 14 runs of 300 attempts, 8 with the model and 6 without, plus 4 short code tests.
Final runs: seeds 1, 2, 3 for each arm, 1,000 attempts, runs/kick/sac-model/{1,2,3} and runs/kick/sac/{1,2,3} (called model and twin here).

RESULTS (balls kicked of 30 unseen starts, seeds 1/2/3, rendered camera)
attempts   model        twin        PPO
100        5/3/1        0/3/0       2/0/0
300        8/10/11      0/7/1       4/8/0
1,000      12/15/16     10/4/14     7/9/10
Same starts, simplified training camera, 1,000 attempts (added after seeing the results, to explain the drop from training):
           22/22/23     15/12/25    17/11/18

Repeat scoring with seeded motor delays (2 more x 30 starts; pooled 90 trials per run, %, seeds 1/2/3; runs/kick/history/rescore.json)
attempts   model        twin        PPO
100        12/10/4      0/12/0      -
300        19/43/37     2/27/2      14/19/2
1,000      48/46/59     36/16/51    22/31/31     (PPO at ~11,000: 71/78/82; Claude at 15: 100/100/100)
Correction: at 300 attempts the runs of model and twin overlap (19 < 27), unlike in the first scoring.

## Correction: fresh action noise per start (60 trials per version, versions from 100 attempts on)
The scorer had replayed one action-noise sequence on every start for PPO and SAC. Corrected 3-run means: model 9/36/52% at 100/300/1,000; twin 3/11/38%;
PPO 1/8/33%, 57% at 4,000, 71% at 8,000, 74% at ~11,000. Ranking unchanged. Old scores: runs/kick/history/results.before_noise_fix.json.
Stress test of the finished versions: duckbench stress kick, runs/kick/stress.json.
