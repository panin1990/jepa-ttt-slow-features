import numpy as np
import torch
from torch import nn


class Core(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(2))

    def forward(self, z, a):
        return (z + a) * self.scale


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(2,2)
        self.projector = nn.Linear(2,2)
        self.action_encoder = nn.Linear(10,2,bias=False)
        self.shared_core = Core()
        self.predictor_output = nn.Linear(2,2,bias=False)
        self.pred_proj = nn.BatchNorm1d(2,eps=0.)
        with torch.no_grad():
            self.action_encoder.weight.copy_(torch.eye(2,10))
            self.predictor_output.weight.copy_(torch.eye(2))


def test_signed_command_scaling_next_frame_targets_and_persistent_optimizer():
    from ttt import Learner
    model=Tiny()
    before={k:v.clone() for k,v in model.state_dict().items()}
    # Sent [3, 5] normalizes to [1, 2]. Slow direction x, weight ratio 4:1.
    learner=Learner(model, torch.tensor([1.,1.]), torch.tensor([2.,2.]),
                    np.diag([4.,1.]).astype('f')/np.sqrt(17.), seed=21)
    for i in range(10):
        z=np.tile(np.arange(25*i,25*(i+1),dtype='f')[:,None],(1,2))
        value=learner.observe(z,np.tile([3.,5.],(25,1)))
        if i==3:
            assert abs(value - (16*16+9)/17)<1e-4
        if i not in (3,5,9):
            assert value is None
    for k,v in model.state_dict().items():
        if k.startswith(('encoder.', 'projector.')) or 'running_' in k or 'tracked' in k:
            assert torch.equal(before[k],v)
        else:
            assert not torch.equal(before[k],v)
    assert all(state['step'].item()==3 for state in learner.optimizer.state.values())
    assert not model.training and not model.encoder.weight.requires_grad
