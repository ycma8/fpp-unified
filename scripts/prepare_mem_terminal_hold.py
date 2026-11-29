"""Generate a Mem terminal hold recipe from training action histories."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fpp.datasets import episode_directory
from fpp.training import recipe
from fpp_libero_mem.terminal_hold import (
    DEFAULT_ARM_TOLERANCE, DEFAULT_GRIPPER_THRESHOLD, near_hold_actions,
)
from scripts.download_icl import write_json

CONTROL_HZ = 20


def build_hold_recipe(data_root, base, arm_tolerance, gripper_threshold):
    if not 0 <= arm_tolerance <= 1 or not 0 < gripper_threshold <= 1:
        raise ValueError('Invalid hold detection thresholds')
    manifest_bytes = (data_root/'manifest.json').read_bytes()
    episodes = [r for r in json.loads(manifest_bytes)['episodes'] if r['split']=='train']
    if not episodes:
        raise ValueError('No Mem training episodes found')

    hold_action = np.array([0, 0, 0, 0, 0, 0, -1])
    longest_steps, longest_episode, longest_raw = 0, None, 0
    terminal_lengths = []
    for episode in episodes:
        actions = np.load(episode_directory(data_root,episode)/'actions.npy',mmap_mode='r')
        if actions.shape != (episode['length'],7) or not len(actions) or not np.isfinite(actions).all():
            raise ValueError(f"Invalid actions for {episode['episode']}")
        nonterminal = np.flatnonzero(~(actions == hold_action).all(axis=1))
        end = int(nonterminal[-1])+1 if len(nonterminal) else 0
        terminal_lengths.append(len(actions)-end)
        if not terminal_lengths[-1]:
            raise ValueError(f"Episode {episode['episode']} has no terminal hold")
        longest_raw = max(longest_raw,len(actions))

        # Strip the terminal hold, then count only pauses between active actions.
        paused = near_hold_actions(actions[:end],arm_tolerance,gripper_threshold)
        active = np.flatnonzero(~paused)
        if len(active)<2:
            continue
        interior = paused[active[0]:active[-1]+1]
        changes = np.diff(np.r_[False,interior,False].astype(np.int8))
        starts = np.flatnonzero(changes==1)
        lengths = np.flatnonzero(changes==-1)-starts
        if len(lengths) and int(lengths.max())>longest_steps:
            index = int(lengths.argmax())
            longest_steps = int(lengths[index])
            longest_episode = dict(task=episode['task'],episode=episode['episode'],
                start_control_step=int(active[0]+starts[index]))

    # Advance to the first whole second strictly above the empirical maximum.
    hold_steps = (longest_steps//CONTROL_HZ+1)*CONTROL_HZ
    stride = base['history_stride']
    longest_extended = (longest_raw + hold_steps + stride - 1)//stride
    result = dict(base)
    result.pop('extend_terminal_hold',None)
    result.update(sequence_capacity=max(base['sequence_capacity'],longest_extended),
        attention_backend='flex',append_eoe=False,
        extra_terminal_hold_steps=hold_steps,inference_hold_control_steps=hold_steps,
        hold_arm_tolerance=arm_tolerance,hold_gripper_threshold=gripper_threshold,
        target_supervision=f'all sampled observations with {hold_steps} extra terminal hold control steps',
        terminal_hold_statistics=dict(
            training_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
            train_episodes=len(episodes),control_hz=CONTROL_HZ,
            longest_intermediate_hold_steps=longest_steps,longest_intermediate_hold_episode=longest_episode,
            original_terminal_hold_steps_min=min(terminal_lengths),
            original_terminal_hold_steps_max=max(terminal_lengths)))
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--base-recipe',type=Path,default=ROOT/'configs/stride5_horizon10.json')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--arm-tolerance',type=float,default=DEFAULT_ARM_TOLERANCE)
    parser.add_argument('--gripper-threshold',type=float,default=DEFAULT_GRIPPER_THRESHOLD)
    args = parser.parse_args()
    result = build_hold_recipe(args.data_root,recipe(args.base_recipe),args.arm_tolerance,args.gripper_threshold)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.output,result)
    print(json.dumps(dict(output=str(args.output),extra_terminal_hold_steps=result['extra_terminal_hold_steps'],
        inference_hold_control_steps=result['inference_hold_control_steps'],**result['terminal_hold_statistics'])))
