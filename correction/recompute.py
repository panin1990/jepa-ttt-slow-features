"""Recompute the TwoRoom tables from binary outcomes, without dependencies."""
import csv
from pathlib import Path
from statistics import quantiles

MODELS = {3072: 'SADL 3072', 3073: 'SADL 3073', 3074: 'SADL 3074', 0: 'LeWM'}


def load(name, n, columns):
    data = {m: {} for m in MODELS}
    with Path(__file__).with_name(name).open(newline='', encoding='ascii') as f:
        reader = csv.reader(f)
        if next(reader) != ['model', 'task'] + columns:
            raise ValueError('Unexpected columns')
        for row in reader:
            model, task, *hits = map(int, row)
            if (task in data[model] or len(hits) != len(columns)
                    or not set(hits) <= {0, 1}):
                raise ValueError('Invalid or duplicate outcome')
            data[model][task] = hits
    for m, tasks in data.items():
        if set(tasks) != set(range(1, n + 1)):
            raise ValueError('Incomplete task set')
        data[m] = [tasks[i] for i in sorted(tasks)]
    return data


def indices():
    # PCG64 initial state and increment for NumPy default_rng(3072).
    state = 290261463218885171902733127851363405084
    increment = 135571729755959595389556466948683276587
    mask = (1 << 64) - 1
    while True:
        state = (state * 47026247687942121848144207491837523525 + increment) % (1 << 128)
        x = (state ^ (state >> 64)) & mask
        r = state >> 122
        word = ((x >> r) | (x << (64 - r))) & mask
        # Bounded integers in [0, 200), low half first, with rejection.
        for half in (word & 0xffffffff, word >> 32):
            product = half * 200
            if product % (1 << 32) >= (1 << 32) % 200:
                yield product >> 32


def intervals(data):
    differences = {m: [row[-1] - row[-2] for row in rows] for m, rows in data.items()}
    samples = {m: [] for m in data}
    stream = indices()
    for _ in range(10000):
        draw = [next(stream) for _ in range(200)]
        for m, delta in differences.items():
            samples[m].append(sum(delta[i] for i in draw) / 2)
    for m, values in samples.items():
        cuts = quantiles(values, n=40, method='inclusive')
        yield m, (cuts[0], cuts[-1])


def main():
    columns = [f'{search}_{cost}_{arm}' for search in ('r64', 'cem')
               for cost in ('l2', 'random', 'training') for arm in ('raw', 'corrected')]
    data = load('correction.csv', 200, columns)
    print('CEM, training: L2 raw/corrected (%), SFA raw/corrected (%), delta [95%], interaction (pp)')
    for m, (low, high) in intervals(data):
        rates = [sum(col) / 2 for col in zip(*data[m])]
        a, b, c, d = rates[6:8] + rates[10:12]
        print(MODELS[m], a, b, c, d, f'{d-c:+g} [{low:g}, {high:g}] {d-c-b+a:+g}')
    print('SFA delta (pp): R64 random/training, CEM random/training')
    for m, rows in data.items():
        counts = list(map(sum, zip(*rows)))
        print(MODELS[m], *(f'{(counts[i+1]-counts[i])/2:+g}' for i in (2, 4, 8, 10)))
    print('Archive: forecast, simulator, gains, losses (counts)')
    for m, rows in load('oracle.csv', 300, ['forecast', 'simulator']).items():
        print(MODELS[m], *map(sum, zip(*rows)), rows.count([0, 1]), rows.count([1, 0]))


if __name__ == '__main__':
    main()
