# TwoRoom: corrected action scaling and an offline control

29 December 2026 · [Alexander Panin](https://orcid.org/0009-0003-3750-5870) · Experimental update, not peer reviewed

**The original LeWM result at normal movement strength was overstated.** Using action statistics from the training data raised the starting success rate with slow-feature scoring (SFA) from 55.34% to 75.13%. The increase in the SFA advantage over latent L2 after test-time training (TTT) fell from 30.21 to 10.81 percentage points. At reduced movement strength it fell from 68.88 to 63.67 points.

**Matching the number of updates on archived training data did not reproduce the gains from new experience.** With SFA for evaluation, TTT outperformed the offline control by 16.02–59.64 points across the eight conditions. The planner used only L2 during collection. These comparisons do not separate the timing of updates from the distribution of experience.

[Task outcomes](outcomes.csv) · [All estimates](results.csv) · [Recompute](analyze.py) · [Experiment code](../methods/) · [Original study design](../PROTOCOL.md)

## What changed with correct action normalization?

Original LeWM used a zero mean and an approximate shared standard deviation of 0.78603774 in the [December 26 report](https://github.com/panin1990/jepa-ttt-slow-features/tree/668f5913e78e0d7458b176f6a567fcac48419b20). We reran that condition as a paired control. The corrected run used the per-axis mean (0.00309342, −0.05298254) and population standard deviation (0.86754736, 0.86863831), estimated on all 910,809 complete action rows of the [training archive](https://huggingface.co/datasets/quentinll/lewm-tworooms/tree/6903a2de048b13819d812da0b4dd661290bc01e4). These are rounded here. We changed both action generation and normalization for learning. SADL had its own statistics and did not require this correction.

Counts are **L2 / SFA** successes out of 768 per scoring rule. Interaction = (SFA − L2) after TTT minus (SFA − L2) before TTT, in percentage points (pp).

| Movement | Scaling | Before | After TTT | Interaction [95% interval], pp |
|---|---|---:|---:|---:|
| 70% | Previous | 10 / 94 | 3 / 616 | +68.88 [63.02, 74.61] |
| 70% | Corrected | 14 / 141 | 6 / 622 | +63.67 [58.20, 68.88] |
| Normal | Previous | 15 / 425 | 31 / 673 | +30.21 [27.86, 32.81] |
| Normal | Corrected | 16 / 577 | 43 / 687 | +10.81 [6.12, 14.71] |

The paired change in interaction was −19.40 pp [−23.70, −15.62] at normal movement and −5.21 [−11.85, +1.43] at reduced movement. The second interval includes zero. These are secondary comparisons. This update concerns adaptation, **not** the separate experiment with a fixed affine forecast correction.

## Does extra training alone explain the result?

Same checkpoints, matched optimizer steps and command counts. Each cell again shows **L2 / SFA** successes out of 768. The last column compares the two training regimes **under SFA only**, not the interaction above. Original LeWM uses corrected scaling.

| Checkpoint | Movement | Before | Offline | TTT | TTT − offline [adjusted interval], pp |
|---|---|---:|---:|---:|---:|
| SADL 3072 | 70% | 3 / 45 | 0 / 47 | 9 / 340 | +38.15 [27.60, 47.27] |
| SADL 3072 | Normal | 4 / 168 | 4 / 166 | 10 / 386 | +28.65 [18.49, 41.28] |
| SADL 3073 | 70% | 1 / 48 | 1 / 38 | 3 / 203 | +21.48 [14.45, 29.17] |
| SADL 3073 | Normal | 3 / 239 | 1 / 229 | 11 / 352 | +16.02 [4.43, 25.78] |
| SADL 3074 | 70% | 1 / 76 | 1 / 74 | 2 / 454 | +49.48 [34.77, 62.63] |
| SADL 3074 | Normal | 1 / 324 | 1 / 303 | 5 / 568 | +34.51 [26.82, 42.06] |
| Original LeWM | 70% | 14 / 141 | 21 / 164 | 6 / 622 | +59.64 [52.73, 65.10] |
| Original LeWM | Normal | 16 / 577 | 39 / 564 | 43 / 687 | +16.02 [11.59, 20.57] |

### Design and limitations

- This is a paired follow-up on the same far-goal tasks (175 to <250 px by path length), not an independent replication. The local protocol was fixed before the pilot, not publicly preregistered. Search uses CEM with 300 samples, 30 iterations and 30 elites. Success requires coming within 16 px in 150 steps. No affine forecast correction or imitation prior.
- Each stream starts from the same checkpoint. Online collection uses 64 episodes × 150 commands with L2. Offline uses 128 segments × 75 commands from distinct original training episodes at normal movement. Both perform 131 AdamW updates of 64 windows each. Offline weights are the same across movement conditions. Evaluation compares both costs on the same weights within each arm without updating them.
- The archive has short episodes. Windows may not cross boundaries. Invalid starts at a cut are redrawn from valid starts in the same segment pair available at that time. There are 7,168 eligible windows offline versus 8,384 online. The experience distribution, policy and update timing are not independently controlled. We did not compare against delayed training on the same newly collected trajectories.
- Paired bootstrap of 12 whole streams of 64 held-out tasks each, 100,000 draws (seed 3072). Primary intervals use a Bonferroni correction across eight comparisons for 95% family coverage; other intervals are descriptive 95%. Tail precision is limited with 12 streams. All eight primary estimates exceeded +5 pp with intervals above zero, the prespecified criterion. This does not mean all lower bounds exceed +5 pp. TTT beat offline under SFA in 94 of 96 stream-condition cells; these are not independent replications.
- L2 was near the floor on these far goals. We cannot infer that SFA is uniquely effective, or generalize to nearer goals, other environments or physical robots.

### Recalculate locally

From the repository root with Python and NumPy (tested with 2.2.6):

```sh
python3 followup/analyze.py
python3 -B -m unittest discover -s followup
```

`outcomes.csv` contains one row per paired evaluation (two scoring rules). Gain codes 7 and 10 mean 70% and normal movement. Task `j` indexes `pairs[64+j]` in the corresponding [original archive](../data/) for that stream. `old_base` and `old_online` are the original LeWM scaling controls. The original SADL baseline and online runs and the LeWM old-scaling controls matched the earlier success indicators task by task. The underlying 43,008 evaluations include those repeated controls.
