import json

import numpy as np

from fpp_libero_mem.terminal_hold import TerminalHoldPolicy


def test_terminal_hold_does_not_latch_on_idle_or_interrupted_hold_and_resets():
    hold = np.tile([0., 0., 0., 0., 0., 0., -1.], (10, 1))
    grasp = hold.copy()
    grasp[0, 6] = 1
    late_grasp = hold.copy()
    late_grasp[7, 6] = 1
    almost_hold = hold.copy()
    almost_hold[:, 0] = .01

    class Policy:
        config = {'horizon': 10}
        stride = 5

        def reset(self):
            self.calls = 0

        def predict(self, *_):
            self.calls += 1
            return chunks[self.calls-1]

    chunks = [hold] * 5 + [late_grasp] + [hold] * 5 + [grasp]
    chunks += [almost_hold] * 3 + [late_grasp] + [almost_hold] * 4
    base = Policy()
    policy = TerminalHoldPolicy(base)
    for index, expected in enumerate(chunks):
        result = policy.predict(None, None)
        if index < len(chunks)-1:
            assert not policy.latched
            np.testing.assert_array_equal(result, expected)
    assert policy.stop_control_step == (len(chunks)-1)*base.stride
    np.testing.assert_array_equal(result, hold)
    np.testing.assert_array_equal(policy.predict(None, None), hold)
    assert base.calls == len(chunks)
    policy.reset()
    assert not policy.latched and policy.model_calls == base.calls == 0


def test_three_second_hold_counts_executed_actions_only_and_resets_on_motion():
    hold = np.tile([0., 0., 0., 0., 0., 0., -1.], (10, 1))
    grasp = hold.copy()
    grasp[0, 6] = 1
    almost_hold = hold.copy()
    almost_hold[:, 0] = 0.01
    almost_hold[5:, 6] = 1
    moving = almost_hold.copy()
    moving[4, 0] = 0.1

    class Policy:
        config = {'horizon': 10, 'inference_hold_control_steps': 60}
        stride = 5

        def reset(self):
            self.calls = 0

        def predict(self, *_):
            chunk = chunks[self.calls]
            self.calls += 1
            return chunk

    # A motion on the final executed action clears the entire previous streak.
    chunks = [hold]*13 + [grasp] + [almost_hold]*10 + [moving] + [almost_hold]*12
    base = Policy()
    policy = TerminalHoldPolicy(base)
    for expected in chunks:
        assert policy.needs_features
        np.testing.assert_array_equal(policy.predict(None, None), expected)
        assert not policy.latched
    assert not policy.needs_features and policy.executed_hold_steps == 60
    np.testing.assert_array_equal(policy.predict(None, None), hold)
    np.testing.assert_array_equal(policy.predict(None, None), hold)
    assert policy.stop_control_step == len(chunks)*base.stride
    assert base.calls == len(chunks)
    policy.reset()
    assert policy.needs_features and not policy.latched and policy.executed_hold_steps == 0


def test_prepare_hold_recipe_uses_training_pause_and_rounds_strictly_above(tmp_path):
    from scripts.prepare_mem_terminal_hold import build_hold_recipe

    hold = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
    moving = hold.copy()
    moving[0] = 0.1
    pause = hold.copy()
    pause[0] = 0.01
    actions = np.vstack((moving, np.tile(pause,(40,1)), moving, np.tile(hold,(80,1))))
    cache = tmp_path/'train'
    cache.mkdir()
    np.save(cache/'actions.npy',actions)
    manifest = dict(episodes=[
        dict(task=1,episode='demo_1',split='train',cache='train',length=len(actions)),
        dict(task=1,episode='demo_2',split='val',cache='unavailable',length=1000),
    ])
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    spec=build_hold_recipe(tmp_path,dict(history_stride=5,sequence_capacity=20),0.02,0.8)
    stats=spec['terminal_hold_statistics']
    assert stats['train_episodes']==1 and stats['longest_intermediate_hold_steps']==40
    assert stats['original_terminal_hold_steps_max']==80
    assert spec['extra_terminal_hold_steps']==spec['inference_hold_control_steps']==60
    assert spec['sequence_capacity']==37 and not spec['append_eoe']
