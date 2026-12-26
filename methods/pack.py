import hashlib
from pathlib import Path


HERE = Path(__file__).resolve().parent
MODELS = ('3073', '3074', '3072', 'lewm')
SOURCES = ('run.py', 'bridge.py', 'basis.py', 'study.py', 'cem.py', 'summary.py', 'pack.py')


def check_tasks(phase, coordinates):
    # Pin proposed tasks before seeing outcomes, including across machines.
    expected = {'pilot': 'd61f0ddbe7f10378af2baf2a72dd1d3a0dc45826c29150660c6a539c16f81e63',
                'study': 'bb01b612d4017e2b0deb149449128279b8568787701bc2a53a2bf44ef9b67e70'}
    value = hashlib.sha256(coordinates).hexdigest()
    if value != expected[phase]:
        raise ValueError('task coordinates do not match planned phase')
    return value
