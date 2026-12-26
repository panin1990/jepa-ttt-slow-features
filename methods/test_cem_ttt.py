import numpy as np
import pytest

def test_pair_order_excludes_true_ties_and_halves_predicted_ties():
    import cem_ttt as c
    assert c.agreement([1, 1, 3], [0, 2, 0]) == .25

def test_interaction_is_on_l2_collected_weights_not_sfa_collected():
    import cem_ttt as c
    h = np.zeros((3,2,64), bool)
    h[0,1,:8] = True
    h[1,0,:12] = True
    h[1,1,:24] = True
    h[2,1,:48] = True
    assert c.interaction(h) == 6.25
    with pytest.raises(ValueError): c.interaction(h[:,:,:63])

def test_arm_grid_matches_primary_and_control_dimensions():
    import cem_ttt as c
    assert c.grid('start',0)['cem','train']==64
    assert c.grid('cem_l2',64)['cem','random']==8
    assert c.grid('cem_sfa',8)=={('cem','l2'):8,('cem','train'):8}
    assert len(c.grid('random_l2',64))==6
    assert c.grid('cem_l2',64)['iid','train']==8
