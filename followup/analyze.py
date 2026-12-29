"""Paired TwoRoom follow-up. Task j indexes pairs[64+j] in the original stream."""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ('base', 'offline', 'online', 'old_base', 'old_online')
METRICS = ('l2', 'sfa')


def load(lines):
    rows = csv.reader(lines)
    if next(rows, []) != 'model gain stream task arm l2 sfa'.split():
        raise ValueError('unexpected header')
    outcomes = {}
    for model, gain, stream, task, arm, l2, sfa in rows:
        key = model, int(gain), int(stream), int(task), arm
        if key in outcomes or not {l2, sfa} <= {'0', '1'}:
            raise ValueError(f'duplicate or nonbinary: {key}')
        outcomes[key] = int(l2), int(sfa)

    groups = {}
    routes = {}
    for model in ('3072', '3073', '3074', 'lewm'):
        arms = ARMS if model == 'lewm' else ARMS[:3]
        for gain in (7, 10):
            hits = np.empty((12, len(arms), 64, 2), dtype=bool)
            for s in range(12):
                for i, arm in enumerate(arms):
                    for j in range(64):
                        key = model, gain, s, j, arm
                        if key not in outcomes:
                            raise ValueError(f'missing outcome: {key}')
                        hits[s, i, j] = outcomes.pop(key)
                name = f'{model}_{gain}_{s:02}.npz'
                with np.load(HERE.parent / 'data' / name) as old:
                    if (old['model'] != model or old['gain'] != gain/10 or old['stream'] != s
                            or not np.array_equal(routes.setdefault(s, old['pairs']), old['pairs'])):
                        raise ValueError(f'unpaired stream: {name}')
                    controls = [3, 4] if model == 'lewm' else [0, 2]
                    for i, prefix in zip(controls, ('start_0', 'cem_l2_64')):
                        for k, metric in enumerate(('l2', 'train')):
                            times = old[f'{prefix}_cem_{metric}']
                            if (times.dtype.kind not in 'iu' or np.any((times < 0) | (times > 150))
                                    or not np.array_equal(times > 0, hits[s, i, :, k])):
                                raise ValueError(f'control mismatch: {name} {prefix} {metric}')
            groups[model, gain] = hits
    if outcomes:
        raise ValueError('unexpected outcomes')
    return groups


def contrasts(hits):
    rates = 100 * hits.mean(axis=2)
    gap = rates[:, :, 1] - rates[:, :, 0]
    pairs = [('offline', 1, 0), ('online', 2, 0), ('online_minus_offline', 2, 1)]
    if hits.shape[1] == 5:
        pairs += [('old_online', 4, 3), ('corrected_base', 0, 3), ('corrected_online', 2, 4)]
        yield 'corrected_minus_old_interaction', gap[:, 2]-gap[:, 0]-gap[:, 4]+gap[:, 3]
    for label, i, j in pairs:
        for k, metric in enumerate(METRICS):
            yield f'{label}_{metric}', rates[:, i, k] - rates[:, j, k]
        yield f'{label}_interaction', gap[:, i] - gap[:, j]


def report(groups):
    draws = np.random.default_rng(3072).integers(12, size=(100000, 12))
    for (model, gain), hits in groups.items():
        n = hits.shape[0] * hits.shape[2]
        for arm, counts in zip(ARMS, hits.sum(axis=(0, 2))):
            for metric, count in zip(METRICS, counts):
                yield model, gain, f'count_{arm}_{metric}', n, count, '', '', '', '', ''
        for key, x in contrasts(hits):
            tail = 2.5/8 if key == 'online_minus_offline_sfa' else 2.5
            lo, hi = np.percentile(x[draws].mean(axis=1), [tail, 100-tail])
            yield model, gain, key, n, '', x.mean(), lo, hi, tail, (x > 0).sum()


if __name__ == '__main__':
    with (HERE / 'outcomes.csv').open(newline='') as source:
        groups = load(source)
    with (HERE / 'results.csv').open('w', newline='') as output:
        writer = csv.writer(output, lineterminator='\n')
        writer.writerow('model gain quantity n count pp lo hi tail positive'.split())
        writer.writerows(report(groups))
