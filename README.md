# Balni broom pick: sim-first ACT policy

Simulation study for **Balni**, an AlohaMini2-based mobile manipulator with AM-ARM200 arms. The task is to grasp a broom handle lying on a table and lift it. The real hardware wasn't ready yet, so the whole loop runs in SAPIEN first:

**scripted expert → domain-randomized demos → LeRobot dataset → ACT policy → evaluation and stress tests**

Everything ran on one RTX 5090 workstation inside a `lerobot 0.7` container (torch 2.11, CUDA 12.8).

<p align="center">
  <img src="media/v3_all_seed3000_ok.gif" width="840"><br>
  <em>v3 policy under every perturbation at once (pose, yaw, mass, latency, motor gains, visuals). Panels left to right: debug view, head camera (policy input), wrist camera (policy input).</em>
</p>

## Results

A trial counts as a success when the broom ends up more than 6 cm above the table after 300 control steps. Each stress-test condition samples its own parameters outside the **v1** training range.

| Condition | v1 | v2 | **v3** | v3 expert |
|---|---|---|---|---|
| Normal range (20 seeds) | 95% | 95% | 90% | – |
| Position offset | 70% | 70% | **80%** | 90% |
| Yaw offset | 80% | 90% | 90% | 50% |
| Heavy broom / COM offset | 90% | 80% | 90% | 80% |
| Control latency | 100% | 100% | 100% | 80% |
| Motor gain scaling | 90% | 100% | 100% | 70% |
| Visual (colors, light, camera jitter) | 100% | 100% | 80% | 80% |
| **All at once** | 40% | 30% | **70%** | 30% |

Stress-test rows use 10 seeds each, so one episode is 10 points. Raw per-episode results are in [`results/`](results).

### What changed between versions

- **v1:** ACT trained on demos from the original scripted expert under moderate domain randomization (DR).
- **v2:** the same expert with much wider DR: position ±6 cm, yaw ±29°, mass up to 300 g, gains 0.5–1.5×, latency up to 4 steps, random colors and lighting, and 2× camera jitter. The normal-range score held, but the combined condition did not improve (30%).
- **v3:** fixed the expert first, then regenerated all demos: 120 wide-DR plus 40 normal-range, 160 episodes and 32k frames in total. Training ran 80k steps at batch size 8, about 34 min. The combined condition went from 30% to **70%**.

### Fixing the expert (the change that mattered)

v2's wider randomization didn't help, which pointed at data quality rather than data diversity. The scripted expert succeeded only about 40% of the time. Diagnostics in [`diagnostics/`](diagnostics) walked through the hypotheses:

1. **Is it out of reach?** No. A reachability sweep over broom x, y and yaw (`reach_ik.py`, `reach2.py`) showed the whole table region is reachable. A *perfectly vertical* top-down grasp is kinematically infeasible here: the best achievable finger tilt is 35–60° regardless of torso lift. The old IK weighted orientation so heavily (0.1) that it gave up 13–40 mm of position to chase verticality.
2. **Is it IK precision?** Only partly. Making the IK position-first (orientation weight 0.03) cut the error to about 5–7 mm, but barely moved the success rate.
3. **Root cause: the gripper was closing on air.** Classifying failures (`expert_fail.py`) showed the broom wasn't being pushed. The fingers just closed beside the handle. Finger joint position gave it away: about 0.8 rad when stopped by the handle, versus about 1.3 rad (fully closed) on failures. The probed tool-center point was about **1.5 cm off**. A grid search over grasp offsets (`grasp_grid*.py`) settled on dx = −1.5 cm, dz = −2 mm.

| Expert | Success, held-out seeds |
|---|---|
| Original | 21/50 (42%) |
| Position-first IK + grasp-point correction | **45/50 (90%)** |

During v3 demo generation the fixed expert succeeded 91% of the time in the normal range and 54% in the wide range (vs. about 38% before). Only successful episodes are kept, which is why the policy can beat its own expert in the stress tests.

## Videos

| v3, all perturbations: success | v3, all perturbations: failure |
|---|---|
| ![](media/v3_all_seed3000_ok.gif) | ![](media/v3_all_seed3001_fail.gif) |

| v3, normal range: success | v1, all perturbations: failure |
|---|---|
| ![](media/v3_normal_seed2000_ok.gif) | ![](media/v1_all_seed3000_fail.gif) |

The original mp4 files are in [`media/`](media), including a v3 normal-range failure (`v3_normal_seed2019_fail.mp4`).

## Caveats

- **The stress test is not fully out-of-distribution for v3.** Its conditions were drawn outside the *v1* range, but most now fall inside v3's wider training range. A fresh stress test outside the v3 range, with more seeds, is the next step.
- **Small samples.** The stress test uses 10 seeds per condition and the normal range uses 20. The v3 drop from 95% to 90% on the normal range is one episode.
- **Sim only.** The 1.5 cm TCP correction is a reminder that the real arm's tool-center point needs calibrating, for example by grasping an object at a known pose, before transferring.

## Layout

```
sim/
  balni_env.py     SAPIEN scene: AlohaMini2 URDF loader, table, broom, joint limits
  scripted.py      Episode + scripted expert (IK planner, domain randomization, BALNI_WIDE=1 for wide DR)
  gen_demos.py     roll out the expert, keep successes as .npz
  to_lerobot.py    convert .npz demos into a LeRobotDataset (env: DS_ROOT, DS_REPO, DS_GLOB, DS_STREAM)
  eval_act.py      evaluate an ACT checkpoint on held-out seeds (saves mp4 + results.json)
  eval_hard.py     stress test: pos / yaw / heavy / latency / gains / visual / all
  run_v2.sh, run_v3.sh   end-to-end pipelines (demos → convert → train → eval)
diagnostics/       reachability, IK limit, expert-failure and grasp-offset analyses
results/           eval and stress-test JSON for v1, v2, v3, plus reach_ik.json
media/             evaluation videos (mp4) and GIF previews
```

## Running

The scripts assume the AlohaMini2 URDF and meshes at the paths set in `sim/balni_env.py`, plus a SAPIEN venv; the robot assets are not included in this repo. Training uses the stock LeRobot CLI:

```bash
lerobot-train --policy.type=act --dataset.repo_id=local/balni_broom_v3 \
  --dataset.root=lerobot_broom_v3 --dataset.video_backend=pyav \
  --steps=80000 --batch_size=8 --output_dir=runs/act_broom_v3 --policy.push_to_hub=false
```

Policy inputs are the head camera, the wrist camera and joint state (6 arm joints + gripper); outputs are action chunks of joint targets.
