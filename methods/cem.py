"""Single-task CEM for normalized actions (stable-worldmodel 0.1.1; see README.md)."""

import torch


@torch.inference_mode()
def plan(cost, *, seed, device, samples=300, iterations=30, elite=30):
    """Minimize cost([samples, 25, 2]) -> [samples]; return the final [25, 2] mean."""
    rng = torch.Generator(device=device).manual_seed(seed)
    mean = torch.zeros(1, 5, 10, device=device, dtype=torch.float32)
    std = torch.ones_like(mean)
    batch = torch.arange(1, device=device).unsqueeze(1).expand(-1, elite)
    for _ in range(iterations):
        noise = torch.randn(1, samples, 5, 10, generator=rng, device=device, dtype=torch.float32)
        actions = noise * std.unsqueeze(1) + mean.unsqueeze(1)
        actions[:, 0] = mean  # Draw even this slot to preserve the reference RNG stream.
        costs = cost(actions.reshape(samples, 25, 2))
        assert isinstance(costs, torch.Tensor), "cost must return a tensor"
        assert costs.shape == (samples,), f"expected ({samples},) costs, got {costs.shape}"
        indices = torch.topk(costs.unsqueeze(0), k=elite, dim=1, largest=False).indices
        selected = actions[batch, indices]
        mean = selected.mean(dim=1)
        std = selected.std(dim=1)
    return mean.reshape(25, 2)
