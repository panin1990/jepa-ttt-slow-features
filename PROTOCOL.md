# TwoRoom adaptation: design, controls and data dictionary

This describes the December 26 experiments. For corrected Original LeWM action scaling and matched offline training, see the [December 29 follow-up](followup/).

This is an English summary prepared after the runs. The design and staging rule were fixed locally on 25 December 2026, after exploratory 64-plan work on 3073 and before the main CEM results. They were not publicly preregistered.

## Design

Use distant goals (shortest path 175 to <250 pixels). For each stream `s=0..11`, draw 128 tasks with seed `68000000+s`. Collect on the first 64 and evaluate on the second 64. Use the same pairs across checkpoints and dynamics. Gain is 0.7 or 1.0. Each decision selects a 25-command sequence. Use up to six decisions; a hit is distance <16 pixels at any step. Collection runs all 150 steps. CEM uses 300 samples, 30 iterations and 30 elites. The SFA basis comes from training trajectories, not the test buffer.

No imitation prior or fixed forecast correction. Adapt prediction components while keeping the visual encoder fixed. In the primary condition only L2 guides collection. On each held-out set, score with both L2 and SFA before and after 64 collection episodes without updating during evaluation. A separate copy collects with SFA. The estimand is a difference of differences in success, not prediction error. The SFA effect is a property of a scoring rule used inside closed-loop search: changing the rule can change later candidates and visited states.

## Staging and uncertainty

Proceed beyond 3073 only if its gain-0.7 interaction is at least +5 percentage points and the paired 95% interval lies above zero. Use fresh streams relative to the exploratory study. The other seven checkpoint/dynamics cells use the same magnitude threshold and Bonferroni-adjusted intervals. The stage decision was made on the first checkpoint, not on a pooled average. Bootstrap whole streams jointly (100,000 draws, NumPy default_rng seed 3072). Intervals are descriptive; 12 streams give limited tail precision. Do not treat the eight cells as independent samples. Per-stream differences and leave-one-out means are available from `analyze.analyze('3073')['7']['primary']` and the corresponding keys for other cells.

## Controls

Collecting with SFA instead of L2, then testing with SFA, raised the hit count from 203 to 337 on 3073 at gain 0.7 but reduced it from 673 to 645 on original LeWM at gain 1.0. This changes the training experience and weights, unlike switching only evaluation cost.

Additional diagnostics use the **first eight** held-out tasks per stream (96 per condition), not the full 768. With L2-guided CEM collection and the training basis, the interaction on original LeWM at gain 1.0 was −20.83 pp with 64 random plans and +34.38 pp with CEM. On 3073 at gain 0.7, it was +52.08 with 64 random plans, +14.58 with 9,000 independent Gaussian proposals and +18.75 with CEM. These procedures differ in more than sample count. First-decision diagnostics use random plans, not CEM elites, and cannot establish a mechanism.

## Archive layout

One NumPy archive per checkpoint × gain code (`7` or `10`) × stream. Load with `numpy.load(..., allow_pickle=False)`. `pairs` contains 128 start/goal coordinate pairs. `seed` is the planner seed base. `manifest` identifies the original run bundle, not this release. `*_hash` identifies the weights; weights are not in these files.

`{arm}_{step}_{search}_{metric}` arrays give first hit steps 1–150 or 0 for failure. Arms: `start`, `cem_l2`, `cem_sfa`, `random_l2`. Step is collection episodes. Searches: `cem`, `random` (64), `iid` (9,000). Metrics: `l2`, `train` (training SFA), `random` (random-trajectory SFA). `*_losses` records training losses. `*_diag` is 8 tasks × 7 quantities × 64 candidates: squared prediction error, predicted goal cost, actual goal cost in L2, then the same three in SFA, then actual pixel distance. Use `analyze.py` to reconstruct all controls. Input integrity checks require Python without `-O`.
