"""One GPU, one frozen model, one explicitly selected phase. No network calls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from importlib.metadata import version

import numpy as np
import torch

from study import episode

from pack import HERE, MODELS, SOURCES, check_tasks


def settings(mode):
    if mode == 'pilot':
        return dict(n=2, pairs=25122061, actions=25122100)
    if mode == 'study':
        return dict(n=200, pairs=25122062, actions=25122200)
    raise ValueError('unknown phase')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(path, **items):
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez(f, **items)
    os.replace(tmp, path)


def json_text(obj):
    return json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + '\n'


def prepare(folder, spec):
    manifest = folder / 'manifest.json'
    text = json_text(spec)
    if manifest.exists():
        if manifest.read_text() != text:
            raise ValueError('inputs changed; use a separate output directory')
    else:
        folder.mkdir(exist_ok=True, parents=True)
        if any(folder.iterdir()):
            raise ValueError('missing manifest in non-empty output')
        with manifest.open('x') as f:
            f.write(text)


def projection(path, signature, build):
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if z['signature'].item() != signature:
                raise ValueError('basis fingerprint mismatch')
            p = torch.from_numpy(z['projection'])
    else:
        p = build()
    if (p.shape != (192,192) or p.dtype != torch.float32 or
            not torch.isfinite(p).all() or not p.any()):
        raise ValueError('invalid training projection')
    if not path.exists():
        dump(path, signature=signature, projection=p.numpy())
    return p


def record(path, signature, model, training, xy, seed):
    if not path.exists():
        first = np.zeros((2,6), dtype=np.int16)
        length = np.zeros_like(first)
        seconds = np.zeros((2,6))
        commands = np.zeros((2,6,150,2), dtype='f')
        positions = np.zeros_like(commands)
        for j,k in np.ndindex(2,6):
            t = time.monotonic()
            hit, a, pos = episode(model, training, xy, j, k, seed)
            seconds[j,k] = time.monotonic() - t
            first[j,k], length[j,k] = hit, len(a)
            commands[j,k,:len(a)] = a
            positions[j,k,:len(a)] = pos
        dump(path, signature=signature, xy=xy, seed=seed, first=first, length=length,
             seconds=seconds, commands=commands, positions=positions)
    # Validate new and resumed records by the same path, including the first-hit rule.
    with np.load(path, allow_pickle=False) as z:
        if (z['signature'].item() != signature or z['seed'].item() != seed or
                not np.array_equal(z['xy'], xy)):
            raise ValueError('task or manifest mismatch')
        first, length, seconds = z['first'], z['length'], z['seconds']
        pos, actions = z['positions'], z['commands']
    if (any(x.shape != (2,6) for x in (first, length, seconds)) or
            pos.shape != (2,6,150,2) or actions.shape != pos.shape or
            not all(np.isfinite(x).all() for x in (seconds, pos, actions))):
        raise ValueError('invalid saved task')
    for j,k in np.ndindex(2,6):
        n = int(length[j,k])
        idx = np.flatnonzero(np.linalg.norm(pos[j,k,:n] - xy[1], axis=1) < 16)
        hit = int(idx[0])+1 if len(idx) else 0
        if first[j,k] != hit or n != (25*((hit+24)//25) if hit else 150):
            raise ValueError('invalid first-hit record')
    return first > 0, seconds


def finish(folder, mode, hits, times):
    shape = (settings(mode)['n'], 2, 6)
    if hits.shape != shape or times.shape != shape:
        raise ValueError('incomplete run')
    report = {'phase':mode, 'seconds_per_task':float(times.sum((1,2)).mean()),
              'seconds_per_search':times.sum((0,2)).tolist()}
    if mode == 'study':
        from summary import report as summarize
        report.update(summarize(hits))
    out = folder / 'result.json'
    tmp = out.with_suffix('.partial')
    tmp.write_text(json_text(report))
    os.replace(tmp, out)


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase', choices=['pilot','study'])
    cli.add_argument('--model', choices=MODELS, required=True)
    cli.add_argument('--root', type=Path, required=True, help='public input directory')
    cli.add_argument('--data', type=Path, required=True, help='verified training H5')
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    if not torch.cuda.is_available():
        cli.error('CUDA required; never fall back to a local CPU/MPS run')
    import bridge, basis
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(42)
    data_hash = basis.verify(args.data)
    root = args.root.resolve()
    opts = settings(args.phase)
    xy = bridge.tasks(root, opts['pairs'], opts['n'])
    if (xy.shape != (opts['n'],2,2) or not np.isfinite(xy).all() or
            len(np.unique(xy.reshape(-1,4),axis=0)) != opts['n']):
        raise ValueError('invalid or duplicate tasks')
    spec = dict(model=args.model, phase=args.phase, seeds=opts, data=data_hash,
                tasks=check_tasks(args.phase, xy.tobytes()),
                gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                versions={p:version(p) for p in ('torch','numpy','gymnasium','h5py','hdf5plugin')},
                sources={f:digest(HERE/f) for f in SOURCES},
                inputs={f:digest(root/f) for f in bridge.files(args.model)})
    folder = args.out / args.phase / args.model
    prepare(folder, spec)
    signature = digest(folder/'manifest.json')
    model = bridge.load(root, args.model, 'cuda')
    cache = folder/'training.npz'
    training = projection(cache, signature, lambda: basis.fit(args.data, model.encode)).to('cuda')
    signature += ':' + digest(cache)
    print(f'Inputs and SFA ready after {time.monotonic()-start:.2f}s', flush=True)
    results = []
    for i, pair in enumerate(xy):
        task = folder / f'{i:03d}.npz'
        results.append(record(task, signature, model, training, pair, opts['actions']+6*i))
        print(f'{i+1}/{len(xy)}; {results[-1][1].sum():.2f}s per task', flush=True)
    finish(folder, args.phase, *(np.stack(items) for items in zip(*results)))
    print('Complete:', folder, 'peak CUDA bytes:', torch.cuda.max_memory_allocated())


if __name__ == '__main__':
    main()
