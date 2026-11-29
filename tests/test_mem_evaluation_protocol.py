from types import SimpleNamespace

import pytest
import torch

from fpp_libero_mem.evaluation import validate_trial_plan
from fpp_libero_mem.incremental import VisualKVCache
from fpp_libero_mem.prefix_model import PrefixTemporalRoPEEncoder


def test_trial_plan_preserves_test_state_hashes_and_horizons():
    membership = dict(episodes=[dict(task=1, source='task.hdf5:demo_1', split='train')],
                      evaluation_trials=[dict(task=1, source='task.hdf5:demo_2',
                                              initial_state_sha256='heldout-hash', horizon=200)])
    trial = dict(task=1, source='task.hdf5', episode='demo_2', init_sha256='heldout-hash', horizon=200)
    validate_trial_plan(membership, [trial])
    with pytest.raises(ValueError, match='hash'):
        validate_trial_plan(membership, [dict(trial, init_sha256='wrong-state')])
    with pytest.raises(ValueError, match='horizon'):
        validate_trial_plan(membership, [dict(trial, horizon=100)])


@torch.inference_mode()
def test_history_window_forgets_dropped_features_and_preserves_positions():
    torch.manual_seed(17)
    config = dict(visual_dim=16, cameras=1, grid_size=2, max_steps=8, checkpoint_visual=False,
                  feature_dim=8, visual_heads=2, ffn_ratio=2, visual_layers=2, text_dim=6)
    model = SimpleNamespace(visual=PrefixTemporalRoPEEncoder(config).eval())
    text = torch.randn(1, 6)
    frames = torch.randn(3, 1, 4, 8)
    windowed = VisualKVCache(model, history_frames=2)
    changed = VisualKVCache(model, history_frames=2)
    full = VisualKVCache(model)
    for frame in frames[:2]:
        torch.testing.assert_close(windowed.encode(frame, text), full.encode(frame, text))
    changed.encode(-frames[0], text)
    changed.encode(frames[1], text)

    actual = windowed.encode(frames[2], text)
    torch.testing.assert_close(actual, changed.encode(frames[2], text))
    replay = VisualKVCache(model)
    replay.window_start = 1
    replay.encode(frames[1], text)
    torch.testing.assert_close(actual, replay.encode(frames[2], text))
    replay.reset()
    replay.encode(frames[1], text)
    assert not torch.allclose(actual, replay.encode(frames[2], text))
    assert not torch.allclose(actual, full.encode(frames[2], text))

    windowed.reset()
    full.reset()
    torch.testing.assert_close(windowed.encode(frames[2], text), full.encode(frames[2], text))
