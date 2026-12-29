"""Exercise the staged runner on CPU with cheap synthetic planning and dynamics."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn


class Core(nn.Module):
    def forward(self, z, a):
        return z + a


class Scene:
    def __init__(self):
        self._net = nn.Module()
        self._net.action_encoder = nn.Linear(10, 192)
        self._net.predictor = self._net.shared_core = Core()
        self._net.predictor_output = self._net.pred_proj = nn.Identity()
        self.fit = {'P': torch.eye(192)}
        self.mu, self.std = torch.tensor(0.), torch.tensor(2.)

    def walk(self, pos, commands):
        return np.tile(pos, (25, 1))

    def frame(self, point):
        return np.zeros(192, 'f')

    def encode(self, frames):
        return torch.from_numpy(frames)


@pytest.fixture
def staged(tmp_path, monkeypatch):
    import followup_run as runner
    import bridge, cem_ttt
    monkeypatch.chdir(tmp_path)
    Path('SHA256SUMS').write_text('fixture')
    Path('offline').mkdir()
    np.savez('norm.npz', mu=[1., 2.], std=[3., 4.])
    monkeypatch.setattr(bridge, 'load', lambda root, name, device, *, keys: Scene())
    def tasks(root, seed, n):
        return np.arange(n*4, dtype='f').reshape(n, 2, 2)
    monkeypatch.setattr(bridge, 'tasks', tasks)
    decisions = []
    def choose(m, pos, target, seed, search, metric):
        decisions.append((seed, search, metric))
        # Identical raw online and offline data must give identical updates.
        return np.full((25, 2), 5., 'f')
    monkeypatch.setattr(cem_ttt, 'choose', choose)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda: 'fixture')
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    return runner, decisions


def offline(stream, n):
    np.savez(f'offline/{stream}.npz', model='3073' if stream == 12 else 'lewm',
             stream=stream, z=np.zeros((2*n, 75, 192), 'f'),
             a=np.full((2*n, 75, 2), 5., 'f'))


def test_redraw_never_crosses_segment_or_reads_future(staged):
    runner, _ = staged
    import ttt
    replay = runner.OfflineReplay(seed=17)
    original = ttt.Replay(seed=17)
    for start in range(0, 300, 25):
        rows = np.arange(start, start+25)[:, None]
        commands = np.repeat(rows, 2, axis=1)
        ids = replay.observe(rows, commands)
        reference = original.observe(rows, commands)
        if ids is not None:
            np.testing.assert_array_equal(ids, reference)
        end = start+25
        if end < 100:
            continue
        # Oversample the boundary so that each allowed range is exercised.
        pair = (end-100)//150
        sample = 131*pair + np.tile(np.arange(56, 75), 500)
        z, a = replay.windows(sample)
        starts = z[:, 0, 0].astype(int)
        assert set(starts) == set(range(150*pair, 150*pair+56)) | set(
            range(150*pair+75, min(end-19, 150*pair+131)))
        np.testing.assert_array_equal(starts, a[:, 0, 0])
        np.testing.assert_array_equal(starts+15, z[:, -1, 0])
    with pytest.raises(IndexError):
        replay.windows([2*131+56])


def test_full_run_matched_raw_replay_and_corrected_vs_original(staged):
    runner, decisions = staged
    offline(11, 64)
    runner.main(['lewm', '23'])
    with np.load('results/lewm_10_11.npz') as f:
        assert f['arms'].tolist() == ['base', 'offline', 'online', 'old_base', 'old_online']
        assert f['metrics'].tolist() == ['l2', 'train']
        assert f['hits'].shape == (5, 2, 64) and f['hits'].dtype == bool and f['hits'].all()
        assert f['pairs'].shape == (128, 2, 2)
        assert (f['task_seed'], f['seed'], f['replay_seed']) == (68000011, 69011264, 70000011)
        assert f['updates'].tolist() == [0, 131, 131, 0, 131]
        assert f['replay'].tolist() == [0, 8384, 8384, 0, 8384]
        assert f['valid_replay'].tolist() == [0, 7168, 8384, 0, 8384]
        assert f['mu'].tolist() == [[1, 2]]*3 + [[0, 0]]*2
        assert f['std'].tolist() == [[3, 4]]*3 + [[2, 2]]*2
        base, off, on, old, old_on = f['hashes']
        assert base == old and off == on and len({base, off, old_on}) == 3
        np.testing.assert_array_equal(f['losses'][1], f['losses'][2])
    evals = [(69011648+6*i, 'cem', k) for k in ('l2', 'train') for i in range(64)]
    train = [(69011264+i, 'cem', 'l2') for i in range(384)]
    assert decisions == evals*2 + train + evals*2 + train + evals
    with pytest.raises(FileExistsError):
        runner.main(['lewm', '23'])


def test_pilot_full_horizon_without_results(staged, capsys):
    runner, decisions = staged
    offline(12, 2)
    runner.main(['3073', '0', '--pilot'])
    assert len(decisions) == 3*2*2*6 + 2*6
    assert min(s for s, _, _ in decisions) == 69012288
    timing = json.loads(capsys.readouterr().out)
    assert set(timing) == {'base', 'offline', 'online'}
    assert all(seconds > 0 for seconds in timing.values())
    assert not list(Path('results').glob('*'))


@pytest.mark.parametrize('meta', [{'model': '3072', 'stream': 12}, {'stream': 12},
                                  {'model': '3073'}, {'model': '3073', 'stream': 1}])
def test_pilot_rejects_bad_cache_metadata_before_planning(staged, meta):
    runner, decisions = staged
    np.savez('offline/12.npz', **meta, z=np.zeros((4, 75, 192), 'f'),
             a=np.zeros((4, 75, 2), 'f'))
    with pytest.raises(ValueError):
        runner.main(['3073', '0', '--pilot'])
    assert not decisions


def test_reject_wrong_indices_and_short_stream(staged):
    runner, _ = staged
    for args in (['-1'], ['24'], ['1', '--pilot'], ['0', '1', '--pilot']):
        with pytest.raises(SystemExit):
            runner.main(['lewm', *args])
    offline(0, 2)
    with pytest.raises(ValueError):
        runner.main(['lewm', '0'])
    assert not list(Path('results').glob('*'))


def test_pilot_does_not_include_extra_segments(tmp_path):
    # Missing pilot slice or mismatched command order breaks the runner contract.
    import encode_followup as e
    frames=np.arange(5*75*3,dtype='uint8').reshape(5,75,1,1,3)
    a=frames[:,:,0,0,:2].astype('f')
    def encode(x):
        return np.tile(x[:,0,0,:],(1,64)).astype('f')
    e.save(tmp_path,'3073',12,frames,a,encode)
    with np.load(tmp_path/'12.npz') as f:
        assert f['model']=='3073' and f['stream']==12
        assert f['z'].shape==(4,75,192)
        np.testing.assert_array_equal(f['z'][:,:,:2],a[:4])
        np.testing.assert_array_equal(f['a'],a[:4])
    with pytest.raises(ValueError): e.save(tmp_path,'3073',0,frames,a,encode)


def fixture():
    # Episode 1 is too short. The others each have exactly two valid actions.
    return dict(ep_idx=np.array([0, 0, 0, 1, 1, 2, 2, 2]),
                step_idx=np.array([0, 1, 2, 0, 1, 0, 1, 2]),
                pixels=np.arange(24, dtype=np.uint8).reshape(8, 1, 1, 3),
                action=np.array([[1, 0], [2, 0], [np.nan]*2, [9, 1], [np.nan]*2,
                                 [3, 0], [4, 0], [np.nan]*2], np.float32))


def test_distinct_episodes_raw_rgb_and_actions_before_terminal(tmp_path):
    import offline_data
    offline_data.export(fixture(), tmp_path, streams=2, segments=1, length=2)
    observed = {}
    for stream in (0, 1):
        with np.load(tmp_path / f'{stream}.npz') as d:
            assert d['frames'].shape == (1, 2, 1, 1, 3)
            assert d['frames'].dtype == np.uint8
            assert d['actions'].shape == (1, 2, 2)
            assert d['actions'].dtype == np.float32
            assert d['start'].tolist() == [0]
            observed[d['episode'].item()] = (d['frames'].ravel().tolist(), d['actions'].ravel().tolist())
    assert observed == {0: ([0, 1, 2, 3, 4, 5], [1, 0, 2, 0]),
                        2: ([15, 16, 17, 18, 19, 20], [3, 0, 4, 0])}
    with np.load(tmp_path / 'norm.npz') as d:
        np.testing.assert_allclose(d['mu'], [3.8, .2])
        np.testing.assert_allclose(d['std'], [np.sqrt(7.76), .4])


@pytest.mark.parametrize('key,value', [('step_idx', 3), ('action', [np.nan, 1])])
def test_reject_discontinuity_or_invalid_action(tmp_path, key, value):
    import offline_data
    data = fixture()
    data[key][1] = value
    with pytest.raises(ValueError):
        offline_data.export(data, tmp_path, streams=2, segments=1, length=2)


def test_action_predicts_next_position_including_wall_and_door():
    import offline_data
    # y=66 is outside the door, y=61 within it.
    pos = np.array([[99, 71], [99.5, 66], [104.5, 61], [104.5, 61]], np.float32)
    act = np.array([[1, -1], [1, -1], [0, 0], [np.nan]*2], np.float32)
    offline_data.check_motion(pos, act)
    with pytest.raises(ValueError):
        offline_data.check_motion(pos, act[[0, 2, 1, 3]])


def test_normalization_excludes_whole_nan_rows_and_uses_population_variance():
    import offline_data
    actions = np.array([[1, -4], [np.nan, 100], [-3, 2], [0, np.nan]], np.float32)
    mu, std = offline_data.normalization(actions)
    np.testing.assert_array_equal(mu, [-1, -1])
    np.testing.assert_array_equal(std, [2, 3])
    assert mu.dtype == std.dtype == np.float64
