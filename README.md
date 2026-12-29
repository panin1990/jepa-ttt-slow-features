# Does adaptation change the value of slow-feature planning?

[Alexander Panin](https://orcid.org/0009-0003-3750-5870) · Updated 29 December 2026 · TwoRoom experimental report · Not peer reviewed

## [December 29: corrected results and offline control](followup/)

**Please use the corrected Original LeWM estimates.** At normal movement strength, training-set action normalization raised baseline SFA success from 55.34% to 75.13%. The increase in the SFA advantage over L2 after adaptation was **10.81 pp, not 30.21 pp**. At reduced strength it was **63.67 pp, not 68.88 pp**. SADL used separate statistics. The original report is preserved below for comparison.

With the same number of optimizer updates, adaptation on new experience beat further training on archived trajectories under SFA by 16.02–59.64 pp across eight conditions. This does not isolate update timing from the data distribution. [Tables and limitations](followup/) · [Paired outcomes](followup/outcomes.csv) · [Full results](followup/results.csv) · [CPU analysis](followup/analyze.py)

## December 26: original study (previous LeWM normalization)

**A planner can collect experience using only latent L2, yet show a much larger gain from adaptation when evaluated with a slow-feature distance (SFA).** On distant TwoRoom goals, the SFA advantage over L2 grew after adaptation for all four checkpoints at both movement strengths. L2 rarely solved these tasks even before adaptation, so the result does not establish a unique advantage over other effective metrics.

[Per-task data](data/) · [Results CSV](results.csv) · [Analysis](analyze.py) · [Experiment source](methods/) · [Study design and controls](PROTOCOL.md)

## 1 · When a fixed correction stops helping

An [earlier technical note](https://doi.org/10.5281/zenodo.25505781) studied a fixed affine correction to a frozen model's final prediction. A follow-up compared 64 random plans with cross-entropy method (CEM) search and changed the trajectories used to estimate the slow-feature basis. On SADL 3072 and 3073, switching the search procedure alone reversed the sign of the correction's effect under SFA. With CEM and a training-trajectory basis it still helped on 3074. An archive-based simulator check separately asked how much success was possible with better endpoint information.

[Correction study: methods, results and data](correction/)

## 2 · Same adapted weights, different scoring rules (historical)

> The two Original LeWM rows in this plot and table use the previous scaling. See [corrected counts and paired controls](followup/) for current estimates.

The second study **does not use the fixed correction**. We adapted a copy of each checkpoint over 64 episodes, using L2 alone to select actions. We then tested the same updated weights with two ways of scoring plans: squared Euclidean distance to the goal in latent space (L2), or a distance that gives more weight to slowly varying directions (SFA). The same comparison was made before any updates. Evaluation did not update weights.

![Change in the SFA advantage, with paired bootstrap intervals for each checkpoint and movement strength](interaction.svg)

Each count is the number of successes out of 768 held-out tasks per condition. Gain scales movement, not the learning rate. The last column is **(SFA − L2) after − (SFA − L2) before**, in percentage points. It is not the absolute improvement of SFA.

| Checkpoint | Gain | L2 before | SFA before | L2 after | SFA after | Change [interval], pp |
|---|---:|---:|---:|---:|---:|---:|
| SADL 3073 | 0.7 | 1 | 48 | 3 | 203 | +19.92 [14.84, 25.13] |
| SADL 3073 | 1.0 | 3 | 239 | 11 | 352 | +13.67 [5.34, 21.88] |
| SADL 3072 | 0.7 | 3 | 45 | 9 | 340 | +37.63 [27.73, 46.88] |
| SADL 3072 | 1.0 | 4 | 168 | 10 | 386 | +27.60 [17.84, 38.41] |
| SADL 3074 | 0.7 | 1 | 76 | 2 | 454 | +49.09 [33.98, 61.72] |
| SADL 3074 | 1.0 | 1 | 324 | 5 | 568 | +31.25 [25.91, 36.72] |
| Original LeWM | 0.7 | 10 | 94 | 3 | 616 | +68.88 [61.07, 76.56] |
| Original LeWM | 1.0 | 15 | 425 | 31 | 673 | +30.21 [27.21, 33.98] |

The first row was the gate for continuing to other checkpoints. Intervals use paired resampling of 12 streams: 95% for the first row and a Bonferroni correction for the other seven. The interaction was positive in 94 of 96 stream-condition cells. The same streams were reused across conditions; these are **not** 96 independent replications. SFA success itself rose in every row. On Original LeWM at 0.7, SFA gained 522 successes while L2 lost seven.

**Limits.** One simulator, distant goals only, three SADL checkpoints and one original LeWM. Action normalization for the original LeWM is approximate. These are local implementations, not exact reproductions of other authors' systems. The results do not identify the mechanism or show that SFA is always better for collecting experience.

## Recalculate without a GPU

From a clean checkout, with Python 3 and NumPy (tested with 2.2.6):

```sh
python3 -m pip install numpy==2.2.6
shasum -a 256 -c SHA256SUMS  # or sha256sum -c SHA256SUMS
python3 analyze.py
```

This regenerates `results.csv` and `interaction.svg` from 96 stream archives. The [first study](correction/) has its own recalculation instructions. Re-running training is a separate task requiring external assets; see [methods](methods/). No model checkpoints or third-party training trajectories are distributed here.

## Context and reuse

- [Ren et al., Planning from Imitation](https://arxiv.org/html/2612.22322v1): slow-feature scoring and on-policy training; see §§4.3, 5.2 and Tables 7, 10–11. Here experience collection and evaluation scoring are separated, without an imitation prior.
- [JEPA-TTT](https://arxiv.org/html/2610.00722v2): persistent prediction updates. Here a goal image replaces the fixed reward-head setting.
- [Di Prodi, Better Predictions, Worse Plans](https://zenodo.org/records/23548528): planning horizon and temporal cost weighting can change conclusions about adaptation. Here we change the distance used at the endpoint.

Original code, documentation and experiment outputs are available under the [MIT license](LICENSE); third-party materials remain subject to their respective terms. AI assistants contributed to implementation, analysis, checks and preparation of this report. This is a research artifact, not an independent replication or a claim of priority.
