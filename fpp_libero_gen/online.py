"""Online dual-camera support/query data, including BPP low-dimensional fields."""
from collections import defaultdict
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from fpp_libero_mem.data import action_chunks, normalize
from fpp_libero_mem.online import phase_indices, read_images
from .sensorimotor import convert_fields, chunk_fields


def fields(group):
    return convert_fields(group['actions'][:], group['obs/ee_pos'][:],
                          group['obs/ee_ori'][:], group['obs/gripper_states'][:])


class OnlinePairedEpisodes(torch.utils.data.Dataset):
    def __init__(self, root, demo_frames=32, target_steps=32, demo_input='bpp', query_input='bpp'):
        self.root = Path(root)
        self.manifest = json.loads((self.root/'manifest.json').read_text())
        self.episodes = [e for e in self.manifest['episodes'] if e['split'] == 'train']
        self.by_task = defaultdict(list)
        for i, ep in enumerate(self.episodes):
            self.by_task[ep['task']].append(i)
        if not self.episodes or any(len(v) < 2 for v in self.by_task.values()):
            raise ValueError('Each training task needs distinct support/query episodes')
        self.demo_frames, self.target_steps = demo_frames, target_steps
        self.demo_input, self.query_input = demo_input, query_input

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, index):
        m = self.manifest
        ep = self.episodes[index]
        candidates = [i for i in self.by_task[ep['task']] if i != index]
        support = self.episodes[candidates[torch.randint(len(candidates), ()).item()]]
        with h5py.File(ep['raw_file'], 'r') as handle:
            group = handle['data'][ep['episode']]
            indices = phase_indices(ep['length'], m['history_stride'])
            bpp = self.query_input == 'bpp'
            cameras = ['agentview_rgb', 'eye_in_hand_rgb'] if bpp else ['agentview_rgb']
            images = read_images(group, indices, cameras, flip=True)
            if bpp:
                actions, proprio = fields(group)
                actions = actions[1:]  # Query obs[j] -> source actions[j+1:].
                extra = dict(query_proprio=torch.from_numpy(normalize(proprio[indices], m['bpp_normalization']['proprio']).astype('float32')))
                stats = m['bpp_normalization']['action']
            else:
                actions = group['actions'][1:]
                extra, stats = {}, m['normalization']
            targets = action_chunks(actions, indices, m['horizon'])
        with h5py.File(support['raw_file'], 'r') as handle:
            group = handle['data'][support['episode']]
            if self.demo_input == 'bpp':
                actions, proprio = fields(group)
                dids, chunks, positions = chunk_fields(actions, proprio, m['chunk_size'])
                real = read_images(group, dids, ['agentview_rgb', 'eye_in_hand_rgb'], flip=True)
                maximum = m['max_chunks']
                demo = torch.zeros((maximum, *real.shape[1:]), dtype=real.dtype)
                demo[:len(real)] = real
                extra['demo_valid'] = torch.arange(maximum) < len(real)
                for key, values, spec in [('demo_actions', chunks, 'action'), ('demo_proprio', positions, 'proprio')]:
                    data = torch.zeros((maximum, *values.shape[1:]))
                    data[:len(values)] = torch.from_numpy(normalize(values, m['bpp_normalization'][spec]).astype('float32'))
                    extra[key] = data
            else:
                dids = np.linspace(0, support['length'], self.demo_frames).round().astype(int)
                demo = read_images(group, dids, ['agentview_rgb'], flip=True)[:, 0]
        valid = torch.zeros(len(indices), dtype=torch.bool)
        valid[torch.randperm(len(indices))[:self.target_steps]] = True
        return dict(features=images if bpp else images[:, 0], demo=demo,
                    actions=torch.from_numpy(normalize(targets, stats).astype('float32')),
                    valid=valid, image_valid=torch.ones(len(indices), dtype=torch.bool),
                    query_id=ep['id'], support_id=support['id'], task=ep['task'], **extra)
