"""Read-only adapter for the local v1.1.0 TwoRoom sources and cached fits."""
import ast
from types import ModuleType


_SADL = {
    '3072': 'sadl_lewm_tworoom_s3072',
    '3073': 'night/models/raw/3073',
    '3074': 'night/models/raw/3074',
}
_GEOMETRY = 'final/geometry.py'
_TRIAL = 'night/src/trial.py'
_PREPROCESS = 'final/upstream_sfa/pfi/models.py'


def files(name) -> list[str]:
    """Runtime files relative to public; usable without importing the ML stack."""
    common = ['control.py', 'env_spaces.py', 'env_tworoom.py', 'model.py',
              _GEOMETRY, _TRIAL, _PREPROCESS, f'night/runs/{name}/fit.npz']
    if name == 'lewm':
        return common + ['config.json', 'weights.pt']
    if name not in _SADL:
        raise ValueError(f'unknown model: {name}')
    return common + ['sadl_model.py'] + [
        f'{_SADL[name]}/{f}' for f in ('action_stats.json', 'config.yaml', 'weights_epoch_1.pt')]


def _source(path, *, only=(), **bindings):
    """Execute trusted sources without changing cwd, sys.path or sys.modules."""
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    if only:
        # The experiment scripts otherwise create output directories, load old
        # fits relative to cwd and select MPS at import time.
        tree.body = [node for node in tree.body
                     if isinstance(node, ast.FunctionDef) and node.name in only]
    elif bindings:
        # Bind the two flat imports to this root, not a namesake on sys.path.
        tree.body = [node for node in tree.body if not (
            isinstance(node, ast.Import) and len(node.names) == 1
            and node.names[0].asname in bindings)]
    mod = ModuleType(path.stem)
    vars(mod).update(__file__=str(path), **bindings)
    exec(compile(tree, str(path), 'exec'), vars(mod))
    return mod


def tasks(root, seed, n):
    import numpy as np
    geo = _source(root / _GEOMETRY, only=('geo', 'free'), np=np)
    trial = _source(root / _TRIAL, only=('pairs',), np=np, geo=geo.geo, free=geo.free)
    return np.asarray(trial.pairs(seed, n), dtype=np.float32).reshape(n, 2, 2)


def load(root, name, device, *, keys=('u', 'v', 'w', 'P')):
    files(name)  # Reject unknown names before reading any files.
    import numpy as np
    import torch

    root = root.resolve()
    control = _source(root / 'control.py')
    base = _source(root / 'model.py')
    if name == 'lewm':
        net = base.load(root, device=device)
        mu, std = 0., control.actions(101000, 640)[:512].std()
    else:
        sadl = _source(root / 'sadl_model.py', base=base)
        directory = root / _SADL[name]
        net = sadl.load(directory, device=device)
        mu, std = sadl.action_stats(directory)
    with np.load(root / 'night/runs' / name / 'fit.npz', allow_pickle=False) as archive:
        fit = {key: torch.as_tensor(archive[key], device=device) for key in keys}
    spaces = _source(root / 'env_spaces.py')
    env = _source(root / 'env_tworoom.py', swm_spaces=spaces).TwoRoomEnv()
    env.reset(seed=0)  # Only agent and target vary. The target is not rendered.
    preprocess = _source(root / _PREPROCESS).preprocess
    return _Bridge(net, device, control, preprocess, env, mu, std, fit)


class _Bridge:
    def __init__(self, net, device, control, preprocess, env, mu, std, fit):
        import torch
        self._net = net
        self._device = device
        self._control = control
        self._preprocess = preprocess
        self._env = env
        self.mu = torch.as_tensor(mu, dtype=torch.float32, device=device)
        self.std = torch.as_tensor(std, dtype=torch.float32, device=device)
        self.fit = fit

    def encode(self, frames):
        import torch
        with torch.inference_mode():
            x = torch.as_tensor(frames).permute(0, 3, 1, 2)
            return torch.cat([self._net.encode(self._preprocess(b.to(self._device))).cpu()
                              for b in x.split(16)])

    def roll(self, z, actions):
        import torch
        with torch.inference_mode():
            return self._control.roll(self._net, z.to(self._device)[None],
                                      actions.to(self._device)[None], 1.)[0]

    def frame(self, xy):
        self._env._set_state(xy)
        return self._env.render()

    def walk(self, xy, raw_actions):
        import numpy as np
        raw = np.asarray(raw_actions, dtype=np.float32)
        if raw.shape != (25, 2):
            raise ValueError('expected 25 raw (x, y) actions')
        self._env._set_state(xy)
        path = np.empty((25, 2), dtype=np.float32)
        for i, action in enumerate(raw):
            self._env.step(action)
            path[i] = self._env.agent_position.numpy()
        return path

    def random(self, seed):
        return self._control.actions(seed, 64)
