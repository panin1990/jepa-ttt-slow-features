import numpy as np
import pytest


def segment(start):
    t = np.arange(start,start+25,dtype='f')
    return t[:,None], np.stack([t,-t],axis=1)


def test_every_valid_window_once_with_no_cross_episode_contamination():
    from ttt import Replay
    r = Replay(seed=0)
    for i in range(6):
        r.observe(*segment(i*25))
    assert len(r)==131
    r.observe(*segment(1000))
    assert len(r)==137
    z, a = r.windows([0,5,6,130,131,136])
    np.testing.assert_array_equal(z[:,:,0],[[0,5,10,15],[5,10,15,20],[6,11,16,21],
                                            [130,135,140,145],[1000,1005,1010,1015],[1005,1010,1015,1020]])
    assert a.shape==(6,3,10)
    np.testing.assert_array_equal(a[2,1], [11,-11,12,-12,13,-13,14,-14,15,-15])
    with pytest.raises(IndexError):
        r.windows([137])


def test_update_credits_survive_episode_reset_and_draws_stay_paired():
    from ttt import Replay
    a, b = Replay(seed=10), Replay(seed=10)
    updates=[]
    for i in range(6*64):
        x=a.observe(*segment(25*i))
        y=b.observe(*segment(25*i+500))
        if x is None:
            assert y is None
            continue
        updates.append(i+1)
        np.testing.assert_array_equal(x,y)
        assert len(set(x)) == 64 and min(x)>=0 and max(x)<len(a)
    assert updates[:3] == [4,6,10] and len(updates)==131
    assert len(a)==8384


def test_history_is_copied_and_cannot_accept_future_or_partial_data():
    from ttt import Replay
    r=Replay(seed=3)
    z,a=segment(0)
    r.observe(z,a)
    z[:]=999
    a[:]=999
    assert r.windows([0])[0][0,0,0]==0 and r.windows([0])[1][0,0,0]==0
    with pytest.raises(ValueError):
        r.observe(z[:24],a[:24])
    z[7]=np.nan
    with pytest.raises(ValueError):
        r.observe(z,a)
    assert len(r)==6
