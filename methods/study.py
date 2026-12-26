"""TwoRoom: fixed forecast correction × goal cost for each search policy."""
import numpy as np
import torch

import cem


def costs(p, goal, fit, training, policy):
    if policy % 2:
        p = (p - fit['u']) @ fit['w'] + fit['v']
    d = p - goal
    if policy >= 2:
        d = d @ (fit['P'] if policy < 4 else training)
    return d.square().sum(-1)


@torch.inference_mode()
def episode(model, training, xy, search, policy, seed):
    """Return 1-based first hit (0 if none), raw commands and reached positions."""
    device = training.device
    pos, target = xy
    goal = model.encode(np.stack([model.frame(target)]))[0].to(device)
    actions, positions = [], []
    for step in range(6):
        z = model.encode(np.stack([model.frame(pos)]))[0].to(device)
        finite = torch.tensor(True, device=device)

        def score(a):
            value = costs(model.roll(z, a), goal, model.fit, training, policy)
            # Check every CEM iteration but transfer the flag to CPU only once.
            finite.logical_and_(torch.isfinite(value).all())
            return value

        if search == 0:
            raw = model.random(seed + step)
            normalized = (torch.as_tensor(raw, device=device) - model.mu) / model.std
            plan = raw[score(normalized).argmin().item()]
        else:
            normalized = cem.plan(score, seed=seed + step, device=device)
            plan = (normalized * model.std + model.mu).cpu().numpy()
        if not finite.item() or not np.isfinite(plan).all():
            raise FloatingPointError('non-finite score or plan')
        path = model.walk(pos, plan)
        if not np.isfinite(path).all():
            raise FloatingPointError('non-finite position')
        actions.append(plan)
        positions.append(path)
        hit = np.flatnonzero(np.linalg.norm(path - target, axis=1) < 16)
        if hit.size:
            return 25 * step + int(hit[0]) + 1, np.vstack(actions), np.vstack(positions)
        pos = path[-1]
    return 0, np.vstack(actions), np.vstack(positions)
