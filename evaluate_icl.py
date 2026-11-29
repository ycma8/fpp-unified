"""Evaluate a unified online FPP checkpoint on LIBERO-Gen Spatial Combination."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess

import numpy as np
import torch
from filelock import FileLock

from fpp.datasets import ICLDataset
from fpp.inference import load_model
from fpp_libero_gen.data import SPLITS
from fpp_libero_gen.execution import native_action, policy_proprio
from fpp_libero_gen.model import VideoKVCache
from fpp_libero_gen.official import configure, make_env, protocol, reset
from fpp_libero_mem.data import normalize, pad_resize
from fpp_libero_mem.online import OnlineEncoder, checkpoint_digest
from scripts.download_icl import write_json


def support_selection(tasks, task_index, initial_state_index, condition):
    prompt_index = (task_index + 1) % len(tasks) if condition == 'wrong' else task_index
    demo_index = (initial_state_index + (5 if condition == 'same-task-other' else 0)) % 10
    return tasks[prompt_index]['task'], f'demo_{demo_index}'


def shift_support_actions(support):
    actions = support['demo_actions']
    return dict(support, demo_actions=torch.roll(actions, actions.shape[1] // 2, dims=1))


def load_support(dataset, entry, encoder):
    # Match the training input layout. Inference begins with the first frame.
    images, actions, proprio = dataset.segment(entry, phase=0)
    valid = torch.ones((1, len(images)), dtype=torch.bool)
    features = encoder.encode(images[None], valid)
    return dict(demo=features.float(), demo_actions=actions[None].to(encoder.device),
                demo_proprio=proprio[None].to(encoder.device), demo_valid=valid.to(encoder.device))


@torch.inference_mode()
def rollout(env, model, encoder, support, state, stats, chunk_length, flow_steps):
    device = encoder.device
    cache = VideoKVCache(model.visual)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        cache.reset(**support)
    obs, reward, done, _ = reset(env, state)
    while not done and reward < 1:
        images = np.stack([obs[key][-1] for key in ('agentview_image', 'robot0_eye_in_hand_image')])
        pixels = pad_resize(torch.from_numpy(images).movedim(-1, 1))
        features = encoder.encode(pixels, torch.ones(len(pixels), dtype=torch.bool))[None].float()
        proprio = normalize(policy_proprio(obs), stats['proprio']).astype(np.float32)
        query_proprio = torch.from_numpy(proprio)[None].to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            memory = cache.encode(features, query_proprio=query_proprio)
            actions = model.sample_action(memory, cache, steps=flow_steps)[0].float().cpu().numpy()
        # BPP range stats only scale selected dimensions and have no constant mask.
        action_stats = stats['action']
        actions = native_action(actions * np.asarray(action_stats['scale']) + np.asarray(action_stats['center']))
        if not np.isfinite(actions).all():
            raise FloatingPointError('Nonfinite policy action')
        obs, reward, done, _ = env.step(np.clip(actions[:chunk_length], -1, 1))
    return dict(success=bool(max(env.reward) == 1), policy_controls=max(0, len(env.reward)-12))


def main(args):
    raw = (args.data_root/'manifest.json').read_bytes()
    manifest = json.loads(raw)
    if (manifest.get('schema') != 'fpp_unified_icl_v1' or manifest['suite'] != 'combination'
            or manifest['partial_data']):
        raise ValueError('Expected the complete unified LIBERO-Gen Combination manifest')
    model, saved = load_model(args.checkpoint, device=args.device, weights=args.weights, attention_backend='sdpa')
    data_sha = hashlib.sha256(raw).hexdigest()
    if saved['suite'] != 'icl':
        raise ValueError('Expected a LIBERO-Gen checkpoint')
    if saved['data_manifest_sha256'] != data_sha:
        if not args.allow_rebuilt_manifest:
            raise ValueError('Checkpoint and LIBERO-Gen manifest differ')
        if saved['normalization'] != manifest['bpp_normalization']['action']:
            raise ValueError('Checkpoint and LIBERO-Gen action normalization differ')
    if saved['dino_checkpoint_sha256'] != manifest['dino_checkpoint_sha256']:
        raise ValueError('Checkpoint and LIBERO-Gen visual backbone differ')
    config = saved['config']
    stride, horizon, execution = saved['history_stride'], config['horizon'], config['execution_horizon']
    if stride != execution or not 1 <= execution <= horizon:
        raise ValueError('Rollout must follow the trained observation stride and prediction horizon')
    if (stride, horizon, config['demo_frames']) != (manifest['history_stride'], manifest['horizon'], manifest['max_chunks']):
        raise ValueError('Checkpoint and LIBERO-Gen preparation settings differ')
    if math.ceil(550 / execution) > config['max_steps']:
        raise ValueError('Policy history is too short for the 550-control benchmark budget')
    dataset = ICLDataset(args.data_root, stride, horizon, config['demo_frames'], raw_root=args.raw_root)
    test_views = SPLITS['combination']['test']
    tasks = sorted((t for t in manifest['tasks'] if t['view'] in test_views), key=lambda t: t['task'])
    supports = {(ep['task'], ep['episode']): ep for ep in manifest['episodes'] if ep['split'] == 'test_support'}
    if len(tasks) != 10 or len(supports) != 500:
        raise ValueError('Expected ten held-out tasks with 50 demonstrations per task')

    official = configure(args.bpp_root, args.libero_root, args.raw_root or args.data_root,
                         args.output/'libero_config')
    details = protocol(args.bpp_root)
    for root, key in ((args.bpp_root, 'official_source_revision'), (args.libero_root, 'libero_source_revision')):
        resolved = root.resolve()
        revision = subprocess.check_output(['git', '-c', f'safe.directory={resolved.as_posix()}', '-C', str(resolved),
                                            'rev-parse', 'HEAD'], text=True).strip()
        if revision != details[key]:
            raise ValueError(f'Simulator checkout differs from the benchmark revision: {root}')
    details.update(execution_chunk=execution, prediction_horizon=horizon, query_stride=stride,
                   support_phase=0, checkpoint_step=saved['step'], weights=args.weights,
                   flow_steps=args.flow_steps, condition=args.condition,
                   checkpoint_sha256=checkpoint_digest(args.checkpoint), manifest_sha256=data_sha,
                   tasks=args.tasks, trials_per_task=args.trials,
                   rng_seed='4242 + 1000*sorted_task_index + official_init_index')
    if args.condition == 'same-task-other':
        details['support_assignment'] = 'same task, demo_{(initial_state_index + 5) % 10}'
    elif args.condition == 'shifted-actions':
        details['support_action_intervention'] = 'rotate chunk sequence forward by floor(number_of_chunks / 2)'
    protocol_file = args.output/'protocol.json'
    if protocol_file.is_file():
        if json.loads(protocol_file.read_bytes()) != details:
            raise ValueError('Evaluation protocol changed, choose another output directory')
    else:
        write_json(protocol_file, details)
    encoder = OnlineEncoder(manifest, args.dino_checkpoint, args.device, microbatch=args.image_microbatch)
    result = args.output/'trials.jsonl'
    rows = [json.loads(line) for line in result.read_text(encoding='utf-8').splitlines()] if result.is_file() else []
    completed = {(row['task'], row['init_index']) for row in rows}
    expected = {(task['task'], index) for task in tasks[:args.tasks] for index in range(args.trials)}
    if len(rows) != len(completed) or not completed <= expected:
        raise ValueError('Duplicate or unexpected entries in the existing rollout log')
    for number, task in enumerate(tasks[:args.tasks]):
        name, view = task['task'], task['view']
        if all((name, index) in completed for index in range(args.trials)):
            continue
        init_path = official/'init_files'/view/f'{name}.pruned_init'
        # These pickle files are shipped with the trusted, pinned BPP checkout.
        states = torch.load(init_path, map_location='cpu', weights_only=False)
        if len(states) != 50:
            raise ValueError(f'Expected 50 official initial states in {init_path}')
        bddl = official/'bddl_files'/view/f'{name}.bddl'
        env = make_env(bddl, execution_chunk=execution)
        try:
            for index, state in enumerate(states[:args.trials]):
                if (name, index) in completed:
                    continue
                state = np.asarray(state, dtype=np.float64)
                seed = 4242 + 1000 * number + index
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                entry = supports[support_selection(tasks, number, index, args.condition)]
                with torch.inference_mode():
                    demo = load_support(dataset, entry, encoder)
                    if args.condition == 'shifted-actions':
                        demo = shift_support_actions(demo)
                row = rollout(env, model, encoder, demo, state, manifest['bpp_normalization'],
                              execution, args.flow_steps)
                row.update(task=name, init_index=index, seed=seed, support_id=entry['id'],
                           initial_state_sha256=hashlib.sha256(state.tobytes()).hexdigest())
                rows.append(row)
                with result.open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps(row)+'\n')
                print(json.dumps(row), flush=True)
        finally:
            env.close()
    successes = sum(row['success'] for row in rows)
    write_json(args.output/'summary.json', dict(trials=len(rows), successes=successes,
               success_rate=successes/len(rows), full_suite=len(rows) == 500))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ('data-root', 'checkpoint', 'dino-checkpoint', 'bpp-root', 'libero-root', 'output'):
        parser.add_argument('--'+path, type=Path, required=True)
    parser.add_argument('--raw-root', type=Path, help='Relocated raw data root, if different from the manifest')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--weights', choices=['raw', 'ema'], default='ema')
    parser.add_argument('--allow-rebuilt-manifest', action='store_true',
                        help='Use a manifest regenerated from the pinned data sources')
    parser.add_argument('--condition', choices=['correct', 'wrong', 'same-task-other', 'shifted-actions'],
                        default='correct')
    parser.add_argument('--tasks', type=int, choices=range(1, 11), default=10)
    parser.add_argument('--trials', type=int, choices=range(1, 51), default=50)
    parser.add_argument('--flow-steps', type=int, default=10)
    parser.add_argument('--image-microbatch', type=int, default=16)
    args = parser.parse_args()
    if min(args.flow_steps, args.image_microbatch) < 1:
        parser.error('flow-steps and image-microbatch must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    gpu_lock = Path(__file__).resolve().parent/'outputs/gpu.lock'
    gpu_lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(gpu_lock), timeout=0):
        main(args)
