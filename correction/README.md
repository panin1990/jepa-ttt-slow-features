# TwoRoom: when does fixed forecast correction help?

With 64 random plans, correction improved success with slow features on all four frozen checkpoints. With cross-entropy method (CEM) search, it helped only on SADL 3074. This is a test of a fixed map applied to forecasts, not test-time training.

Run `python3 recompute.py` here (Python 3.8+, standard library only). The script rebuilds the three tables from [correction.csv](correction.csv) and [oracle.csv](oracle.csv). It does not rerun a model or simulator. Each row is one checkpoint and task; `model=0` denotes original LeWM, the other codes are SADL single-task LeWM training seeds. Task numbers align across checkpoints **within each file only**. Outcomes are binary (1 = success). No weights, trajectories or images are included.

## Fixed correction on 200 matched tasks

The start and goal were 175 to under 250 pixels apart by path length. Each decision selected a 25-action plan, with at most six decisions. A task succeeded if the agent came strictly within 16 pixels of the goal after any action, even before a plan ended.

Each checkpoint used the same fixed affine map as in [v1.1.0](https://doi.org/10.5281/zenodo.25505781), fitted separately on 512 calibration pairs. It replaces the terminal forecast `p` with `(p - u) W + v` before scoring; the goal stays unchanged. The planner minimizes squared distance to the goal in the original representation (`l2`) or after a slow feature analysis (SFA) projection. SFA emphasizes directions that change slowly along trajectories. `random` and `training` distinguish projections estimated from random-action trajectories and training frames, respectively. Neither updates network weights.

Each search used all three costs with and without correction (`corrected` and `raw`), for 12 policies per task. `r64` executes the lowest-cost of 64 directional random plans. `cem` evaluates 300 plans per iteration for 30 iterations, refits a Gaussian to the best 30 and executes the final mean. Policies share a random seed per task and decision, but CEM candidates can diverge after elite selection.

### CEM with training-frame SFA

Rates are percentages, raw → corrected. Δ is corrected minus raw SFA success in percentage points (pp). Interaction subtracts the corresponding L2 change from Δ.

| Checkpoint | L2 (%) | SFA (%) | Δ [95% interval] (pp) | Interaction (pp) |
|---|---:|---:|---:|---:|
| SADL 3072 | 1 → 0 | 21 → 2.5 | −18.5 [−24.5, −13] | −17.5 |
| SADL 3073 | 1.5 → 0.5 | 30.5 → 3.5 | −27 [−33.5, −20.5] | −26 |
| SADL 3074 | 0 → 0.5 | 39.5 → 52.5 | +13 [+4, +22] | +12.5 |
| LeWM | 1 → 0 | 55.5 → 23.5 | −32 [−40.5, −23] | −31 |

Intervals are descriptive paired bootstrap percentiles (2.5 and 97.5). For each checkpoint, resample 200 whole tasks with replacement 10,000 times. The script reproduces the original PCG64 draws (seed 3072) in task order. No adjustment for multiple comparisons or inference over training seeds.

### Correction effect with SFA (pp)

| Checkpoint | R64 random | R64 training | CEM random | CEM training |
|---|---:|---:|---:|---:|
| SADL 3072 | +21 | +13.5 | −13.5 | −18.5 |
| SADL 3073 | +29 | +12 | −13.5 | −27 |
| SADL 3074 | +33.5 | +13.5 | +38 | +13 |
| LeWM | +13.5 | +2 | −28 | −32 |

Changing search alone reversed the sign for three checkpoints with either projection. This comparison changes candidate generation and execution as well as search budget. The projection protocols also differ in sampling and number of pairs, not just frame source.

## Archived simulator diagnostic: 300 matched tasks

This separate reanalysis uses 64 random plans and the earlier random-action SFA projection. Instead of the uncorrected network forecast, the planner can use each candidate's simulated endpoint, with its representation interpolated from a one-pixel grid. It still ranks plans by SFA distance, not by whether they hit the goal. The horizon and hit rule are unchanged. Gains and losses count tasks that switched from failure to success and vice versa.

| Checkpoint | Forecast successes | Simulator successes | Gains | Losses |
|---|---:|---:|---:|---:|
| SADL 3072 | 22 | 299 | 277 | 0 |
| SADL 3073 | 46 | 292 | 250 | 4 |
| SADL 3074 | 158 | 299 | 141 | 0 |
| LeWM | 194 | 300 | 106 | 0 |

The gap shows how much prediction errors can cost under this policy. The simulator supplies privileged information, **not** a deployable correction or an independent replication. It does not establish that training would close the gap. Both analyses are exploratory and limited to TwoRoom. Original LeWM uses approximate action normalization. These are not exact reproductions of upstream evaluations.

## Public sources

- [Earlier correction study and code v1.1.0](https://github.com/panin1990/forecast-correction-planning/tree/v1.1.0) · [archived release](https://doi.org/10.5281/zenodo.25505781)
- [Planning from imitation](https://arxiv.org/abs/2612.22322) · [reference code](https://github.com/rzh-98/planning-from-imitation/tree/3d3dfd66f7a8b64b63adc51fe698d1d4b39a4b6a)
- [SADL](https://github.com/zju3dv/SADL) · [checkpoints and data](https://huggingface.co/DavidSunok/SADL)
- [LeWM](https://github.com/lucas-maes/le-wm) · [original TwoRoom checkpoint](https://huggingface.co/quentinll/lewm-tworooms) · [TwoRoom training data](https://huggingface.co/datasets/quentinll/lewm-tworooms)
- [Stable WorldModel environment and planner](https://github.com/galilai-group/stable-worldmodel)
