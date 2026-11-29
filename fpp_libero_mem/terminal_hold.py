"""Opt-in, per-episode inference latch for the Mem relative-action controller."""

import numpy as np

DEFAULT_ARM_TOLERANCE = 0.02
DEFAULT_GRIPPER_THRESHOLD = 0.8


def near_hold_actions(actions, arm_tolerance, gripper_threshold):
    return ((np.abs(actions[:, :6]) <= arm_tolerance).all(axis=1)
            & (actions[:, 6] <= -gripper_threshold))


class TerminalHoldPolicy:
    """Latch on sustained near-zero arm motion with an open gripper."""

    def __init__(self, policy, confirmations=4, arm_tolerance=None, gripper_threshold=None,
                 hold_control_steps=None):
        if arm_tolerance is None:
            arm_tolerance = policy.config.get('hold_arm_tolerance', DEFAULT_ARM_TOLERANCE)
        if gripper_threshold is None:
            gripper_threshold = policy.config.get('hold_gripper_threshold', DEFAULT_GRIPPER_THRESHOLD)
        if confirmations < 1 or not 0 <= arm_tolerance <= 1 or not 0 < gripper_threshold <= 1:
            raise ValueError('Invalid terminal hold detector thresholds')
        if not 1 <= policy.stride <= policy.config['horizon']:
            raise ValueError('Execution stride must fit in the predicted chunk')
        self.policy = policy
        self.config = policy.config
        self.stride = policy.stride
        self.confirmations = confirmations
        self.arm_tolerance = arm_tolerance
        self.gripper_threshold = gripper_threshold
        self.hold_control_steps = (policy.config.get('inference_hold_control_steps')
                                   if hold_control_steps is None else hold_control_steps)
        if self.hold_control_steps is not None and self.hold_control_steps<1:
            raise ValueError('Hold duration must be at least one control step')
        hold = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
        self.hold_chunk = np.tile(hold, (self.config['horizon'], 1))
        self.reset()

    @property
    def latched(self):
        return self.stop_control_step is not None

    @property
    def needs_features(self):
        return not self.latched and (self.hold_control_steps is None
                                     or self.executed_hold_steps < self.hold_control_steps)

    def reset(self):
        self.policy.reset()
        self.stop_control_step = None
        self.model_calls = 0
        self.hold_streak = 0
        self.executed_hold_steps = 0
        self.seen_close_command = False

    def predict(self, features, text, flow_steps=10):
        if self.latched:
            return self.hold_chunk.copy()
        control_step = self.model_calls * self.stride
        if not self.needs_features:
            self.stop_control_step = control_step
            return self.hold_chunk.copy()
        chunk = np.asarray(self.policy.predict(features, text, flow_steps))
        if chunk.shape != self.hold_chunk.shape or not np.isfinite(chunk).all():
            raise ValueError('Expected a finite Mem action chunk with seven action dimensions')
        self.model_calls += 1
        executed = chunk[:self.stride]
        if self.hold_control_steps is not None:
            # The next call is made after the caller executes this prefix. Ignore
            # the unexecuted prediction overlap and count only consecutive holds.
            holds = near_hold_actions(executed, self.arm_tolerance, self.gripper_threshold)
            for action, is_hold in zip(executed, holds):
                self.seen_close_command |= bool(action[6] >= self.gripper_threshold)
                self.executed_hold_steps = (self.executed_hold_steps + 1
                                            if self.seen_close_command and is_hold else 0)
            return chunk
        # Only a closing command in the executed prefix counts as task activity.
        self.seen_close_command |= bool(np.any(executed[:, 6] >= self.gripper_threshold))
        looks_like_hold = near_hold_actions(chunk, self.arm_tolerance, self.gripper_threshold).all()
        self.hold_streak = self.hold_streak + 1 if self.seen_close_command and looks_like_hold else 0
        if self.hold_streak >= self.confirmations:
            self.stop_control_step = control_step
            return self.hold_chunk.copy()
        return chunk
