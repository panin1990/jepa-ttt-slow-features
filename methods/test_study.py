import numpy as np
import pytest
import torch


def test_correct_endpoint_only_then_project_and_preserve_raw_l2():
    from study import costs
    f = dict(u=torch.tensor([1., 2.]), v=torch.tensor([3., 0.]),
             w=torch.tensor([[1., 2.], [0., 3.]]), P=torch.diag(torch.tensor([0., 2.])))
    # p=[2,3], corrected=[4,5], g=[1,1]. Projection before correction is wrong.
    train = torch.tensor([[3.], [1.]])
    p, g = torch.tensor([[2., 3.]]), torch.ones(2)
    assert [costs(p, g, f, train, i).item() for i in range(6)] == [5,25,16,64,25,169]


class Grid:
    device = 'cpu'
    mu, std = torch.tensor([.5, -.5]), torch.tensor([.25, .5])
    fit = dict(u=torch.zeros(2), v=torch.zeros(2), w=torch.eye(2), P=torch.eye(2))

    def frame(self, xy):
        return np.array(xy, dtype=np.float32)

    def encode(self, frames):
        return torch.tensor(frames)

    def roll(self, z, actions):
        return z + actions[:, 0]

    def random(self, seed):
        a = np.zeros((64,25,2), dtype='f')
        a[3] = [1., -.5]
        return a

    def walk(self, xy, raw):
        return xy + raw.cumsum(0)


def test_episode_uses_normalized_roll_but_executes_raw_and_checks_intermediate_steps():
    from study import episode
    # At step 4 distance is exactly 16; step 5 must win. Last position is outside.
    m = Grid()
    m.walk = lambda xy, raw: xy + np.c_[raw[:,0].cumsum(), np.zeros(25)] * np.where(np.arange(25)[:,None]<10,1,3)
    steps, actions, path = episode(m, torch.eye(2), np.array([[0.,0.],[20.,0.]],'f'), 0, 0, 71)
    assert steps == 5 and actions.shape == (25,2) and path.shape == (25,2)
    np.testing.assert_array_equal(actions[0], [1.,-.5])
    assert path[-1,0] == 75


def test_full_horizon_no_hit_replans_with_same_noise_across_policies():
    from study import episode
    m = Grid()
    xy = np.array([[1.,1.],[201.,201.]],'f')
    a = episode(m, torch.eye(2), xy, 1, 0, 31)
    b = episode(m, torch.eye(2), xy, 1, 5, 31)
    assert a[0] == b[0] == 0 and a[1].shape == (150,2)
    np.testing.assert_array_equal(a[1], b[1])
    assert not np.array_equal(a[1][:25],a[1][25:50])


def test_non_finite_raw_score_is_never_a_winner():
    from study import episode
    m = Grid()
    m.roll = lambda z, actions: actions[:,0] * float('nan')
    with pytest.raises(FloatingPointError):
        episode(m, torch.eye(2), np.array([[1.,1.],[201.,201.]],'f'), 0, 0, 42)
