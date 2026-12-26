"""Descriptive results for one model on matched tasks."""

import numpy as np


_SEARCHES = ('random64', 'cem')
_POLICIES = ('l2_raw', 'l2_corrected', 'sfa_random_raw', 'sfa_random_corrected',
             'sfa_training_raw', 'sfa_training_corrected')


def _by_policy(values):
    return {search: dict(zip(_POLICIES, row))
            for search, row in zip(_SEARCHES, values.tolist())}


_BASES = ('random', 'training')
_SEED = 3072
_RESAMPLES = 10_000


def _paired_counts(hits, counts):
    # Row zero is observed. Only a small batch of task indices is live at once.
    rng = np.random.default_rng(_SEED)
    samples = np.empty((_RESAMPLES + 1, 2, 6), dtype=np.int64)
    samples[0] = counts
    n = len(hits)
    for start in range(1, len(samples), 64):
        batch = samples[start:start + 64]
        indices = rng.integers(n, size=(len(batch), n))
        hits[indices].sum(axis=1, out=batch)
    return samples


def _contrasts(samples, offset):
    a, b = samples[:, :2].T
    c, d = samples[:, offset:offset + 2].T
    return {'D-C': d - c, 'B-A': b - a, '(D-C)-(B-A)': (d - c) - (b - a),
            'D-A': d - a, 'C-A': c - a}


def _summarize(row, n, baseline=None):
    result = {}
    for name, values in row.items():
        if baseline is not None:
            values = values - baseline[name]
        pp = 100 * values / n
        result[name] = {'estimate_pp': float(pp[0]),
                        'ci95_pp': np.percentile(pp[1:], [2.5, 97.5]).tolist()}
    return result


def report(hits):
    if not isinstance(hits, np.ndarray) or hits.dtype != np.bool_:
        raise TypeError('hits must be a boolean numpy array')
    if hits.shape[1:] != (2, 6) or not len(hits):
        raise ValueError('hits must have shape (n, 2, 6), n > 0')
    n = len(hits)
    counts = hits.sum(axis=0)
    samples = _paired_counts(hits, counts)
    rows = {search: {basis: _contrasts(samples[:, i], offset)
                     for basis, offset in zip(_BASES, (2, 4))}
            for i, search in enumerate(_SEARCHES)}
    return {
        'n': n,
        'counts': _by_policy(counts),
        'rates_pct': _by_policy(100 * counts / n),
        'bootstrap': {'resamples': _RESAMPLES, 'seed': _SEED, 'method': 'paired percentile'},
        'effects': {
            search: {basis: _summarize(row, n) for basis, row in bases.items()}
            for search, bases in rows.items()
        },
        'cem_minus_random64': {
            basis: _summarize(rows['cem'][basis], n, rows['random64'][basis])
            for basis in _BASES
        },
        'training_minus_random': {
            search: _summarize(bases['training'], n, bases['random'])
            for search, bases in rows.items()
        },
    }
