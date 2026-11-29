"""Evaluate a LIBERO-Mem policy on a fixed held-out trial plan."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from filelock import FileLock

from fpp.inference import load_model
from fpp_libero_mem.data import denormalize, pad_resize
from fpp_libero_mem.evaluation import SUBGOALS, rollout, summarize
from fpp_libero_mem.incremental import VisualKVCache
from fpp_libero_mem.online import OnlineEncoder
from fpp_libero_mem.terminal_hold import TerminalHoldPolicy
from scripts.download_icl import digest, write_json


class MemPolicy:
    def __init__(self, checkpoint, weights, device, manifest_sha, *, allow_rebuilt_manifest=False):
        self.device = torch.device(device)
        self.model, saved = load_model(checkpoint, device=device, weights=weights, attention_backend='sdpa')
        if saved['suite'] != 'mem':
            raise ValueError('Expected a LIBERO-Mem checkpoint')
        if saved['data_manifest_sha256'] != manifest_sha and not allow_rebuilt_manifest:
            raise ValueError('Checkpoint and LIBERO-Mem manifest differ')
        self.config = self.model.config if hasattr(self.model, 'config') else saved['config']
        self.stats = saved['normalization']
        self.cache = VisualKVCache(self.model)
        self.step = saved['step']
        self.stride = saved['history_stride']
        self.dino_sha = saved['dino_checkpoint_sha256']

    def reset(self):
        self.cache.reset()

    @torch.inference_mode()
    def predict(self, features, text, flow_steps=10):
        features = features.to(self.device, dtype=torch.float32)[None]
        text = torch.as_tensor(text, dtype=torch.float32, device=self.device)[None]
        memory = self.cache.encode(features, text)
        actions = self.model.action.sample(memory, steps=flow_steps)[0].float().cpu().numpy()
        actions = denormalize(actions, self.stats)
        if not np.isfinite(actions).all():
            raise FloatingPointError('Nonfinite policy action')
        return np.clip(actions, -1, 1).astype(np.float32)


def main(a):
    from libero.libero.envs import OffScreenRenderEnv
    plan = json.loads(a.plan.read_text())['trials']
    manifest_path = a.data_root/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if a.simulator_audit is not None:
        audit = json.loads(a.simulator_audit.read_text())
        if audit['missing'] or audit['changed'] or len(audit['matched']) != 584:
            raise ValueError('Simulator source audit failed')
    text = np.load(a.data_root/'text.npy')
    if text.shape != (10, 512):
        raise ValueError('Invalid frozen task vectors')
    if a.max_trials is not None:
        if not 1 <= a.max_trials <= len(plan):
            raise ValueError('max-trials must lie within the verified trial plan')
        # One trial per task first for a balanced smoke test.
        plan = sorted(plan, key=lambda row: (int(row['episode'].rsplit('_', 1)[-1]), row['task']))[:a.max_trials]
    device = torch.device(a.device)
    manifest_sha = digest(manifest_path)
    base_policy = MemPolicy(a.checkpoint, a.weights, device, manifest_sha,
                            allow_rebuilt_manifest=a.allow_rebuilt_manifest)
    if manifest['dino_checkpoint_sha256'] != base_policy.dino_sha:
        raise ValueError('Checkpoint and LIBERO-Mem visual backbone differ')
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
    if a.history_frames is not None:
        base_policy.cache = VisualKVCache(base_policy.model, history_frames=a.history_frames)
    policy = TerminalHoldPolicy(base_policy) if a.terminal_hold else base_policy
    camera_keys = ('agentview_image', 'robot0_eye_in_hand_image')[:policy.config['cameras']]
    if max((r['horizon']+policy.stride-1)//policy.stride for r in plan) > policy.config['max_steps']:
        raise ValueError('Test horizon exceeds context; do not truncate evaluation')
    encoder = OnlineEncoder(manifest, a.dino_checkpoint, device, 1)
    @torch.inference_mode()
    def encode(rgb):
        if a.terminal_hold and not policy.needs_features:
            return None
        pixels = torch.from_numpy(rgb).movedim(-1, -3).reshape(-1, 3, *rgb.shape[-3:-1])
        valid = torch.ones(len(pixels), dtype=torch.bool)
        return encoder.encode(pad_resize(pixels), valid).flatten(0, 1)
    a.output.mkdir(parents=True, exist_ok=True)
    settings_path = a.output/'settings.json'
    settings = dict(checkpoint=str(a.checkpoint), checkpoint_sha256=digest(a.checkpoint), weights=a.weights,
                    trained_step=base_policy.step,
                    evaluator_sha256=digest(Path(__file__)),
                    simulator_audit_sha256=digest(a.simulator_audit) if a.simulator_audit else None,
                    plan_sha256=digest(a.plan), manifest_sha256=manifest_sha,
                    simulator_revision='0eee0defa4024e51511b6e15a79f30e9620209de',
                    history_stride=policy.stride, execution_steps=policy.stride, flow_steps=10,
                    settle_steps=20, image_transform='flipud', seed=a.seed,
                    trial_seed_rule='base_seed + 1000 * task + episode_number',
                    expected_trials=len(plan), full_suite=len(plan)==200, camera_size=256,
                    camera_keys=list(camera_keys), terminal_hold=a.terminal_hold,
                    runtime=dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                                 platform=sys.platform, render_backend=os.getenv('MUJOCO_GL'),
                                 device=torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu',
                                 matmul_tf32=torch.backends.cuda.matmul.allow_tf32))
    if a.history_frames is not None:
        settings['history'] = dict(frames=a.history_frames, replay='exact_window', temporal_positions='absolute',
                                   cache_source_sha256=digest(Path(__file__).parent/'fpp_libero_mem/incremental.py'))
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError('Existing evaluation settings changed; choose another output')
    write_json(settings_path, settings)
    trials_path = a.output/'trials.jsonl'
    records = [json.loads(line) for line in trials_path.read_text().splitlines()] if trials_path.exists() else []
    done = {(row['task'], row['episode']) for row in records}
    planned = {(row['task'], row['episode']):row for row in plan}
    if len(done) != len(records) or not done <= planned.keys():
        raise ValueError('Duplicate or unexpected saved evaluation trials')
    for row in records:
        if row['horizon'] != planned[row['task'],row['episode']]['horizon']:
            raise ValueError('Saved trial horizon changed')
    started = time.perf_counter()
    write_json(a.output/'status.json', dict(status='running', completed=len(records), total=len(plan), pid=os.getpid()))
    for trial in plan:
        key = trial['task'], trial['episode']
        if key in done:
            continue
        trial_seed = a.seed + 1000*trial['task'] + int(trial['episode'].rsplit('_', 1)[-1])
        random.seed(trial_seed)
        np.random.seed(trial_seed)
        torch.manual_seed(trial_seed)
        initial = np.asarray(trial['initial_state'], dtype=np.float64)
        if hashlib.sha256(initial.tobytes()).hexdigest() != trial['init_sha256']:
            raise ValueError('Trial initial state identity changed')
        bddls = list(a.bddl_root.glob(f"KITCHEN_SCENE1_{trial['task']}_*.bddl"))
        if len(bddls) != 1:
            raise ValueError(f'Expected one task BDDL: {key}')
        env = OffScreenRenderEnv(bddl_file_name=str(bddls[0]), camera_heights=256, camera_widths=256,
                                 camera_depths=False, camera_segmentations=None,
                                 horizon=trial['horizon']+21, ignore_done=True)
        before = time.perf_counter()
        progress = {}

        def observe(step, _):
            progress[step] = len(env.env._satisfied_subgoals)

        try:
            env.seed(trial_seed)
            row = rollout(env, policy, encode, text[trial['task']-1], initial,
                          trial['horizon'], policy.stride, SUBGOALS[trial['task']-1], 'flipud', 20, 10,
                          observer=observe if a.terminal_hold else None, camera_keys=camera_keys)
        finally:
            env.close()
        row.update({k:v for k,v in trial.items() if k!='initial_state'})
        row.update(seed=trial_seed, seconds=time.perf_counter()-before)
        if a.terminal_hold:
            row.update(stop_control_step=policy.stop_control_step,
                       subgoals_at_stop=progress.get(policy.stop_control_step), model_calls=policy.model_calls)
        records.append(row)
        done.add(key)
        with trials_path.open('a') as handle:
            handle.write(json.dumps(row)+'\n')
        write_json(a.output/'summary.json', summarize(records))
        write_json(a.output/'status.json', dict(status='running', completed=len(records), total=len(plan),
                   pid=os.getpid(), elapsed_s=time.perf_counter()-started, latest=row))
        print(json.dumps(row), flush=True)
    write_json(a.output/'summary.json', summarize(records))
    write_json(a.output/'status.json', dict(status='complete', completed=len(records), total=len(plan), pid=os.getpid()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--dino-checkpoint', type=Path, required=True)
    parser.add_argument('--bddl-root', type=Path, required=True)
    parser.add_argument('--simulator-audit', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights', choices=['ema', 'raw'], default='ema')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-trials', type=int)
    parser.add_argument('--terminal-hold', action='store_true', help='Use the checkpoint terminal hold policy')
    parser.add_argument('--history-frames', type=int, help='Evaluate with at most this many observation frames')
    parser.add_argument('--allow-rebuilt-manifest', action='store_true',
                        help='Use a manifest regenerated from the pinned data sources')
    args = parser.parse_args()
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(args.output.parent/'gpu.lock'), timeout=0):
            main(args)
    except BaseException as error:
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output/'status.json', dict(status='failed', pid=os.getpid(), error=repr(error)))
        raise
