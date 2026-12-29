# TwoRoom experiment code

These are two different interventions. `run.py` evaluates **fixed forecast correction** on frozen models. `cem_ttt.py` performs **test-time training (TTT)** without forecast correction. Both compare squared Euclidean distance (L2) with a distance based on slow feature analysis (SFA). `cem.py` implements the cross-entropy method (CEM): 300 candidates, 30 iterations, 30 elites. Each decision executes the final elite mean for 25 steps. Evaluation checks for a distance strictly below 16 pixels at any of up to 150 steps. A saved first-hit time of zero means failure.

## CPU checks, no weights or data

From this directory, in a Python 3.11 environment with NumPy, PyTorch and pytest:

```sh
python -m pytest -q -p no:cacheprovider
python -c 'import bridge; print(*bridge.files("3073"), sep="\n")'
```

The tests use small synthetic inputs to check the planner, costs, replay, optimizer and evaluation design. They do not reproduce the GPU results.

## External requirements for new runs

Use a CUDA build of PyTorch and install NumPy and Gymnasium. The correction runner also requires h5py, hdf5plugin and the `zstd` executable for extraction. Leave PyTorch's default device on CPU. Do not disable Python assertions. GPU runs can be expensive.

Supply a trusted copy of the [earlier TwoRoom study, v1.1.0](https://doi.org/10.5281/zenodo.25505781) (source revision `6e3ca7d9cc57d18fbebb0b5c1c9be579a405c197`) with the exact relative files listed by `bridge.files(model)`. The adapter executes Python from this tree, including the simulator, model loaders, preprocessing and task generator. Inspect these sources and verify checkpoints before use. Model IDs are `3072`, `3073`, `3074` (SADL LeWorldModel) and `lewm` (original LeWM). By default LeWM uses an approximate action scale from simulated commands. The follow-up below also tests training-set statistics.

**A checkout alone is insufficient.** Checkpoints, action statistics, model configurations, calibration arrays, datasets and external implementations are not bundled. Obtain these separately under their respective terms. The scripts do not download them or regenerate the earlier study's calibration. Without matching inputs this is method code, not a turnkey reproduction.

### Frozen correction

In a separate input tree called `frozen`, `night/runs/<model>/fit.npz` must contain float32 `u,v` (192 each), `w,P` (192 × 192 each). The corrected prediction is `(p-u) @ w + v`; `P` is the **random-trajectory** SFA factor. `basis.py` computes a second factor from training frames. Supply [the pinned LeWM TwoRoom archive](https://huggingface.co/datasets/quentinll/lewm-tworooms/tree/6903a2de048b13819d812da0b4dd661290bc01e4) locally. Extraction checks the archive hash and writes the HDF5 and its receipt on a filesystem supporting hard links.

```sh
python -c 'import basis; basis.extract("tworoom.tar.zst", "tworoom.h5")'
python run.py study --model 3073 --root frozen --data tworoom.h5 --out output
```

`study` runs 200 matched tasks; `pilot` runs two different tasks. Under `output/study/3073`, each numbered NPZ has rows random-64 and CEM; columns are L2, random-trajectory SFA and training SFA, each raw then corrected. `training.npz` holds the training factor; `result.json` includes paired task bootstrap summaries.

### TTT

Use a **separate** input tree named `public`, with the same external sources and checkpoints but no existing fit for the chosen model. The staged TTT runs used the **training** factor as `P` in this tree and loaded the random-trajectory factor separately. Never point the following output paths at the original inputs, even through symlinks. Example after the correction run:

```sh
python - <<'PY'
from pathlib import Path
import numpy as np
p = Path('public/night/runs/3073/fit.npz')
p.parent.mkdir(parents=True, exist_ok=True)
with np.load('output/study/3073/training.npz') as t, p.open('xb') as f:
    np.savez(f, P=t['projection'])
with np.load('frozen/night/runs/3073/fit.npz') as r, open('3073-random.npz', 'xb') as f:
    np.savez(f, P=r['P'])
PY
mkdir -p results
sha256sum *.py 3073-random.npz $(python -c 'import bridge; print(*( "public/"+f for f in bridge.files("3073")))') > SHA256SUMS
python cem_ttt.py 3073 0 1
```

Run in a fresh working copy. `SHA256SUMS` records provenance; the runner hashes the file, not its listed inputs. Indices `2*i` and `2*i+1` select gains 0.7 and 1.0 for stream `i` (0–11). The example writes two NPZs in `results`. Each stream uses 64 collection and 64 held-out tasks. Collection always runs to the horizon; the predictor learns from sent commands, not hidden gain. Evaluation does not update weights. `grid` specifies which controls use only eight tasks. The main comparison uses CEM with L2 collection and switches the evaluation metric on the same weights.

### Follow-up: offline versus online adaptation

Use a fresh working copy of these scripts per model, each with its own `public/` tree and training `P` as above. Do not reuse the earlier `results/`: filenames overlap. Keep all model directories next to one shared `raw/` directory. From the first model directory, with the verified `tworoom.h5` and its receipt here, run **once**:

```sh
python - <<'PY'
from pathlib import Path
import basis, h5py, hdf5plugin, offline_data
path = Path('tworoom.h5')
print(basis.verify(path))
out = Path('../raw')
out.mkdir()
with h5py.File(path, 'r') as f:
    offline_data.check_motion(f['pos_agent'][:], f['action'][:])
    offline_data.export(f, out)
PY
```

Keep the default draw of all 13 streams even for a subset: episodes are sampled without replacement across streams. From each model directory (Bash, CUDA), set `model` accordingly:

```sh
set -e
model=3073
if [ "$model" = lewm ]; then cp ../raw/norm.npz .; fi
sha256sum *.py $(python -c 'import bridge,sys; print(*("public/"+f for f in bridge.files(sys.argv[1])))' "$model") > SHA256SUMS
if [ "$model" = lewm ]; then sha256sum norm.npz >> SHA256SUMS; fi
sha256sum -c SHA256SUMS
python encode_followup.py "$model" {0..11}
python followup_run.py "$model" {0..23}
```

For timing only, replace the last two commands with `python encode_followup.py "$model" 12` and `python followup_run.py "$model" 0 --pilot`. This uses four segments and writes no results. Encoding refuses to overwrite caches.

`hits` is a Boolean array indexed by `arms`, `metrics` (L2, training SFA), and 64 held-out tasks. `base` is frozen; `online` collects with CEM/L2; `offline` uses the same cached pre-action frames and recorded actions at both gains. Both learners take 131 updates. Offline replay pairs 75-row segments to keep the online update clock, redrawing windows that cross the join with replacement (7,168 valid starts versus 8,384 online). For LeWM these three arms use per-axis means and population standard deviations over all complete dataset actions. `old_base` and `old_online` retain the approximate scale. SADL keeps checkpoint action statistics.

The original jobs staged separate model trees with a P-only loader, bundled an unused random-trajectory factor and shared raw segments outside the model manifests. Here both scripts request only `P` from the common adapter; the example builds new manifests without that unused factor. The runner separately records hashes of the encoded cache and, for LeWM, the normalization file. The CPU follow-up tests substitute synthetic dynamics and decisions, not a CUDA rerun.

## Provenance and scope

The local CEM implementation follows GalilAI-group's `stable-worldmodel` 0.1.1 solver convention. Training SFA follows [Ren et al.'s implementation](https://github.com/rzh-98/planning-from-imitation/tree/3d3dfd66f7a8b64b63adc51fe698d1d4b39a4b6a). See [MIT notices](NOTICES.txt). These experiments use our own loops and model adapters, not exact reproductions of [Ren et al.](https://arxiv.org/abs/2612.22322) or [JEPA-TTT](https://arxiv.org/abs/2610.00722).

For release, unrelated helpers and deployment code were omitted. The two staged adapter variants share one loader with explicit fit keys. Source and manifest hashes will differ from the original jobs. Device and library differences can change search trajectories even with identical seeds.
