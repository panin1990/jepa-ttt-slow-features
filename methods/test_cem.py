import pytest
import torch

import cem


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_first_draw_and_mean_of_two_cheapest():
    seed = 19
    draw = torch.randn(1, 7, 5, 10, generator=torch.Generator().manual_seed(seed))
    expected = draw.reshape(7, 25, 2)
    expected[0].zero_()

    def cost(actions):
        assert torch.is_inference_mode_enabled()
        torch.testing.assert_close(actions, expected, atol=0, rtol=0)
        return torch.tensor([7., 2., 6., 5., 4., 1., 3.])

    state = torch.get_rng_state()
    plan = cem.plan(cost, seed=seed, device="cpu", samples=7, iterations=1, elite=2)
    assert torch.equal(torch.get_rng_state(), state)
    torch.testing.assert_close(plan, (expected[1] + expected[5]) / 2, atol=0, rtol=0)


@pytest.mark.parametrize("bad_costs", [[1., 2., 3.], torch.zeros(2), torch.zeros(3, 1)])
def test_cost_must_return_one_tensor_value_per_candidate(bad_costs):
    with pytest.raises(AssertionError):
        cem.plan(lambda _: bad_costs, seed=0, device="cpu", samples=3, iterations=1, elite=2)
