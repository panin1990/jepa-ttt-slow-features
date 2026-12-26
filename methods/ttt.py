import numpy as np


class Replay:
    """One stream only: six 25-command decisions per episode, no early stops."""
    def __init__(self, *, seed):
        self.rng = np.random.default_rng(seed)
        self._rows = 0
        self._updates = 0
        self._z = self._a = None

    def __len__(self):
        # A window at offset t becomes eligible after 20 rows, not 15.
        episodes, tail = divmod(self._rows, 150)
        return episodes * 131 + max(0, tail - 19)

    def observe(self, frames, commands):
        """Store frozen pre-action embeddings and SENT commands, never hidden motion."""
        z = np.asarray(frames, dtype=np.float32)
        a = np.asarray(commands, dtype=np.float32)
        if (z.ndim != 2 or z.shape[0] != 25 or not z.shape[1] or a.shape != (25, 2)
                or not np.isfinite(z).all() or not np.isfinite(a).all()):
            raise ValueError('expected 25 finite embedding and command pairs')
        if self._z is None:
            self._z = np.empty((64*150, z.shape[1]), dtype=np.float32)
            self._a = np.empty((64*150, 2), dtype=np.float32)
        if self._rows >= len(self._z) or self._z.shape[1] != z.shape[1]:
            raise ValueError('stream complete or embedding dimension changed')
        block = slice(self._rows, self._rows+25)
        self._z[block], self._a[block] = z, a
        self._rows += 25
        if len(self) >= (self._updates+1)*64:
            self._updates += 1
            return self.rng.choice(len(self), size=64, replace=False)
        return None

    def windows(self, indices):
        ids = np.asarray(indices)
        if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in 'iu'
                or (ids < 0).any() or (ids >= len(self)).any()):
            raise IndexError('window not available')
        episode, offset = np.divmod(ids.astype(np.int64), 131)
        start = (150 * episode + offset)[:, None]
        frames = self._z[start + np.arange(0, 20, 5)]
        commands = self._a[start + np.arange(15)].reshape(len(ids), 3, 10)
        return frames, commands


class Learner:
    """Own one SADL predictor and optimizer per stream. Never use for evaluation."""
    def __init__(self, net, mu, std, factor, *, seed):
        import torch
        self.net = net.eval().requires_grad_(False)
        self.replay = Replay(seed=seed)
        self.mu, self.std = mu, std
        self.factor = torch.as_tensor(factor, device=mu.device, dtype=torch.float32)
        self.params = []
        for part in (net.action_encoder, net.shared_core, net.predictor_output, net.pred_proj):
            self.params.extend(part.requires_grad_(True).parameters())
        self.optimizer = torch.optim.AdamW(self.params, lr=5e-5, weight_decay=.001)

    def observe(self, frames, commands):
        import torch
        if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
            raise RuntimeError('observe must run outside inference/no_grad scopes')
        indices = self.replay.observe(frames, commands)
        if indices is None:
            return None
        frames, commands = self.replay.windows(indices)
        z = torch.as_tensor(frames, device=self.mu.device)
        a = torch.as_tensor(commands, device=self.mu.device).reshape(64, 15, 2)
        a = ((a - self.mu) / self.std).reshape(64, 3, 10)
        self.optimizer.zero_grad(set_to_none=True)
        # The public predict() is decorated with no_grad. Use its differentiable path.
        m = self.net
        h = m.predictor_output(m.shared_core(z[:, :-1], m.action_encoder(a)))
        p = m.pred_proj(h.flatten(0, 1)).reshape_as(h)
        loss = ((p - z[:, 1:]) @ self.factor).square().sum(-1).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('non-finite online prediction loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 1., error_if_nonfinite=True)
        self.optimizer.step()
        return loss.detach().item()
