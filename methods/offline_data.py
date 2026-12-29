"""Extract pre-action TwoRoom segments from the verified HDF5 (see README.md)."""
import numpy as np


def normalization(actions):
    """Ren pfi/evaluate.py: StandardScaler on complete rows, not the sampled subset."""
    valid = actions[~np.isnan(actions).any(axis=1)].astype(np.float64)
    return valid.mean(axis=0), valid.std(axis=0)


def check_motion(pos, actions):
    """Check original transitions against public/env_tworoom.py default collisions."""
    rows = np.flatnonzero(np.isfinite(actions).all(axis=1))
    current = pos[rows]
    after = np.clip(current + 5 * np.clip(actions[rows], -1, 1), 21, 203)
    left = current[:, 0] < 112
    wall = np.abs(after[:, 1] - 49) > 15.75
    after[wall & left & (after[:, 0] > 100), 0] = 99.5
    after[wall & ~left & (after[:, 0] < 124), 0] = 124.5
    bad = np.count_nonzero((pos[rows + 1] != after).any(axis=1))
    if bad:
        raise ValueError(f'{bad} transitions disagree with same-row actions')


def export(data, out, *, streams=13, segments=128, length=75):
    """Sample episodes once across all streams, then a uniform start within each."""
    ep, step, actions = (data[k][:] for k in ('ep_idx', 'step_idx', 'action'))
    offsets = np.r_[0, np.flatnonzero(np.diff(ep)) + 1]
    sizes = np.diff(np.r_[offsets, len(ep)])
    if (len(np.unique(ep)) != len(offsets) or
            not np.array_equal(step, np.arange(len(ep)) - np.repeat(offsets, sizes))):
        raise ValueError('noncontiguous episode or step')
    terminal = np.zeros(len(ep), dtype=bool)
    terminal[offsets + sizes - 1] = True
    if not (np.isnan(actions[terminal]).all() and np.isfinite(actions[~terminal]).all()):
        raise ValueError('expected missing actions only at terminal rows')
    rng = np.random.default_rng(0)
    ids = rng.choice(np.flatnonzero(sizes > length), (streams, segments), replace=False)
    starts = rng.integers(sizes[ids] - length)
    mu, std = normalization(actions)
    np.savez(out / 'norm.npz', mu=mu, std=std)
    pixels = data['pixels']
    frames = np.empty((segments, length, *pixels.shape[1:]), dtype=np.uint8)
    for stream in range(streams):
        rows = offsets[ids[stream]] + starts[stream]
        for i, row in enumerate(rows):
            frames[i] = pixels[row:row + length]
        np.savez_compressed(out / f'{stream}.npz', frames=frames,
                            actions=actions[rows[:, None] + np.arange(length)],
                            episode=ep[rows], start=starts[stream])
