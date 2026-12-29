"""Paired CEM follow-up. Use one working directory per model."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import bridge
import online
import ttt


METRICS = ('l2', 'train')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_offline(path, name, stream):
    with np.load(path) as f:
        if ('model' not in f or f['model'].item() != name or 'stream' not in f
                or f['stream'].dtype.kind not in 'iu' or f['stream'].item() != stream):
            raise ValueError('wrong offline model or stream')
        z, a = f['z'], f['a']
    count = 4 if stream == 12 else 128
    if (z.shape != (count, 75, 192) or a.shape != (count, 75, 2)
            or not np.isfinite(z).all() or not np.isfinite(a).all()):
        raise ValueError('invalid offline episodes')
    return z.reshape(-1, 150, 192), a.reshape(-1, 150, 2)


class OfflineReplay(ttt.Replay):
    """Keep the nominal 150-row clock, but never train across the cut at 75."""
    def windows(self, indices):
        ids = np.asarray(indices)
        if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or (ids < 0).any()
                or (ids >= len(self)).any()):
            raise IndexError('window not available')
        ids = ids.astype(np.int64)
        offset = ids % 131
        invalid = (offset >= 56) & (offset < 75)
        if invalid.any():
            # Keep Replay.observe's sample stream identical to the online arms.
            # At the first update only 62 valid starts exist; redraw with replacement.
            base = ids[invalid] - offset[invalid]
            available = np.clip(len(self)-base-19, 56, 112)
            draw = self.redraw.integers(available)
            ids[invalid] = base + draw + 19*(draw >= 56)
        return super().windows(ids)

    def __init__(self, *, seed):
        super().__init__(seed=seed)
        self.redraw = np.random.default_rng([seed, 1])


def setup(root, name, arm):
    torch.manual_seed(42)
    m = bridge.load(root, name, 'cuda', keys=('P',))
    m.fit['train'] = m.fit.pop('P')
    if name == 'lewm':
        m._net.shared_core = m._net.predictor
        m._net.predictor_output = torch.nn.Identity()
        if not arm.startswith('old_'):
            with np.load('norm.npz') as f:
                m.mu, m.std = (torch.as_tensor(f[k], device=m.mu.device, dtype=torch.float32)
                               for k in ('mu', 'std'))
            if m.mu.shape != (2,) or m.std.shape != (2,):
                raise ValueError('expected per-axis normalization')
    if not (torch.isfinite(m.mu).all() and torch.isfinite(m.std).all() and (m.std > 0).all()):
        raise ValueError('invalid action normalization')
    return m


def adapt(m, arm, train, gain, seed, replay_seed, z, a):
    import cem_ttt
    factor = (np.eye(192) / np.sqrt(192)).astype('f')
    learner = ttt.Learner(m._net, m.mu, m.std, factor, seed=replay_seed)
    if arm == 'offline':
        learner.replay = OfflineReplay(seed=replay_seed)
    losses = []
    for j, pair in enumerate(train):
        if arm == 'offline':
            for t in range(0, 150, 25):
                loss = learner.observe(z[j, t:t+25], a[j, t:t+25])
                if loss is not None:
                    losses.append(loss)
        else:
            losses.extend(cem_ttt.episode(m, pair, gain, seed+6*j, 'cem', 'l2', learner))
    windows = len(learner.replay)
    if windows != len(train)*131 or len(losses) != windows//64 or not np.isfinite(losses).all():
        raise ValueError('incomplete adaptation')
    return losses, windows


def evaluate(m, pair, gain, seed, metric, pilot):
    import cem_ttt
    if not pilot:
        return cem_ttt.episode(m, pair, gain, seed, 'cem', metric) > 0
    # Do not even compute the hit predicate in timing mode.
    pos, target = pair
    for step in range(6):
        cmd = cem_ttt.choose(m, pos, target, seed+step, 'cem', metric)
        path = online._execute(m, pos, cmd, gain)
        if not np.isfinite(path).all():
            raise FloatingPointError('invalid path')
        pos = path[-1]
    return False


def run(name, index, pilot):
    import cem_ttt
    stream = 12 if pilot else index//2
    gain = (.7, 1.)[index % 2]
    n = 2 if pilot else 64
    root = Path('public').resolve()
    dest = Path('results') / f'{name}_{round(10*gain)}_{stream:02}.npz'
    if not pilot and dest.exists():
        raise FileExistsError(dest)
    cache = Path('offline') / f'{stream}.npz'
    z, a = load_offline(cache, name, stream)
    task_seed, seed, replay_seed = 68000000+stream, 69000000+1024*stream, 70000000+stream
    pairs = bridge.tasks(root, task_seed, 128)
    if (pairs.shape != (128, 2, 2) or not np.isfinite(pairs).all()
            or len(np.unique(pairs.reshape(128, 4), axis=0)) != 128):
        raise ValueError('invalid or repeated pairs')
    arms = ['base', 'offline', 'online']
    if name == 'lewm':
        arms.extend(['old_base', 'old_online'])
    hits = np.zeros((len(arms), 2, n), bool)
    losses = np.zeros((len(arms), n*131//64))
    updates = np.zeros(len(arms), int)
    replay = np.zeros(len(arms), int)
    mu, std, hashes, seconds = [], [], [], {}
    for i, arm in enumerate(arms):
        torch.cuda.synchronize()
        start = time.perf_counter()
        m = setup(root, name, arm)
        mu.append(m.mu.expand(2).cpu().numpy())
        std.append(m.std.expand(2).cpu().numpy())
        initial = cem_ttt.digest(m._net)
        if i and initial != hashes[0]:
            raise ValueError('mismatched initialization')
        if not arm.endswith('base'):
            values, replay[i] = adapt(m, arm, pairs[:n], gain, seed, replay_seed, z, a)
            updates[i] = len(values)
            losses[i] = values
        signature = cem_ttt.digest(m._net)
        if updates[i] and signature == initial:
            raise ValueError('unchanged predictor')
        hashes.append(signature)
        for k, metric in enumerate(METRICS):
            for j, pair in enumerate(pairs[64:64+n]):
                hits[i, k, j] = evaluate(m, pair, gain, seed+384+6*j, metric, pilot)
        if cem_ttt.digest(m._net) != signature:
            raise ValueError('evaluation modified weights')
        del m
        torch.cuda.synchronize()
        seconds[arm] = time.perf_counter() - start
    if pilot:
        print(json.dumps(seconds), flush=True)
        return
    valid_replay = replay.copy()
    valid_replay[arms.index('offline')] = n*112
    dest.parent.mkdir(exist_ok=True)
    tmp = dest.with_suffix('.partial')
    with tmp.open('xb') as f:
        np.savez(f, model=name, stream=stream, gain=gain, task_seed=task_seed, seed=seed,
                 replay_seed=replay_seed, pairs=pairs, arms=arms, metrics=METRICS, hits=hits,
                 hashes=hashes, losses=losses, replay=replay, valid_replay=valid_replay,
                 updates=updates, mu=mu, std=std,
                 torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                 manifest=sha(Path('SHA256SUMS')), offline_sha256=sha(cache),
                 norm_sha256=sha(Path('norm.npz')) if name == 'lewm' else '')
    tmp.rename(dest)
    print(dest, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=('3072', '3073', '3074', 'lewm'))
    parser.add_argument('indices', type=int, nargs='+', choices=range(24))
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args(argv)
    if args.pilot and args.indices != [0]:
        parser.error('--pilot requires just index 0')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    for index in args.indices:
        run(args.model, index, args.pilot)


if __name__ == '__main__':
    main()
