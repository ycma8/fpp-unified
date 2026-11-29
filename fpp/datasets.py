"""Raw-image datasets; shared phase/stride/horizon and symmetric ICL segments."""
import json
from pathlib import Path
from collections import defaultdict

import h5py
import numpy as np
import torch

from fpp_libero_mem.data import pad_resize, normalize
from fpp_libero_mem.online import read_images
from fpp_libero_gen.sensorimotor import convert_fields
from .range_io import fetch_range
from .sampling import sample_indices, targets_at, terminal_sample


def episode_directory(root,record):
    # Preserve the original manifest bytes/hash while rebasing caches at runtime.
    return Path(root)/Path(record['cache'].replace('\\','/'))


def rgb_path(record, proxy=None, root=None, offline=False):
    destination=episode_directory(root,record)/'rgb.bin' if root is not None else record['rgb_file']
    if offline:
        destination=Path(destination)
        if not destination.is_file() or destination.stat().st_size!=record['rgb_bytes']:
            raise FileNotFoundError(f'Offline RGB cache missing or wrong size: {destination}')
        return destination
    return fetch_range(record['source_url'],record['rgb_offset'],record['rgb_bytes'],
                       destination,record['source_bytes'],proxy)


class MemDataset(torch.utils.data.Dataset):
    def __init__(self, root, stride=12, horizon=16, capacity=64, offline=False,
                 extend_terminal_hold=False, extra_terminal_hold_steps=0, wrist_root=None):
        self.root=Path(root)
        self.wrist_root=Path(wrist_root) if wrist_root is not None else None
        self.manifest=json.loads((self.root/'manifest.json').read_text())
        self.episodes=[e for e in self.manifest['episodes'] if e['split']=='train']
        self.text=np.load(self.root/'text.npy')
        self.stride,self.horizon,self.capacity=stride,horizon,capacity
        self.offline=offline
        self.extend_terminal_hold=extend_terminal_hold
        if extra_terminal_hold_steps<0 or (extra_terminal_hold_steps and extend_terminal_hold):
            raise ValueError('Choose one terminal hold augmentation')
        self.extra_terminal_hold_steps=extra_terminal_hold_steps
    def __len__(self): return len(self.episodes)
    def __getitem__(self, draw):
        index,seed=draw if isinstance(draw,tuple) else (draw,draw+1)
        rng=torch.Generator().manual_seed(seed)
        ep=self.episodes[index]
        actions=np.load(episode_directory(self.root,ep)/'actions.npy',mmap_mode='r')
        phase=int(torch.randint(self.stride,(),generator=rng))
        if self.extend_terminal_hold or self.extra_terminal_hold_steps:
            hold=np.array([0,0,0,0,0,0,-1],dtype=actions.dtype)
            if not np.array_equal(actions[-1],hold):
                raise ValueError(f"Mem episode {ep['episode']} must end with the open-gripper hold action")
        image_indices=None
        if self.extra_terminal_hold_steps:
            # Extend the control timeline before subsampling. New observations
            # reference the real last image and have normal consecutive positions.
            virtual_length=len(actions)+self.extra_terminal_hold_steps
            indices=sample_indices(virtual_length,self.stride,min(phase,len(actions)-1))
            targets=targets_at(actions,indices,self.horizon)
            indices,inverse=np.unique(np.minimum(indices,len(actions)-1),return_inverse=True)
            image_indices=torch.from_numpy(inverse)
        else:
            indices=sample_indices(len(actions),self.stride,phase)
            indices,targets=terminal_sample(actions,indices,len(actions)-1,self.horizon)
        if len(targets)>self.capacity:
            raise ValueError(f"Mem episode {ep['episode']} needs {len(targets)} time points, capacity is {self.capacity}")
        if self.extend_terminal_hold:
            # Retain the original terminal supervision, then extend it to capacity.
            extra=self.capacity-len(indices)
            tail=np.broadcast_to(hold,(extra,self.horizon,len(hold)))
            targets=np.concatenate((targets,tail))
            # The last native sampled image can already be the same terminal image.
            if indices[-2]==indices[-1]:
                indices=indices[:-1]
            image_indices=torch.arange(self.capacity).clamp_max_(len(indices)-1)
        raw=np.memmap(rgb_path(ep,self.manifest.get('proxy'),self.root,self.offline),dtype='uint8',mode='r',shape=tuple(ep['rgb_shape']))
        pixels=torch.from_numpy(np.ascontiguousarray(raw[indices])).permute(0,3,1,2)
        images=pad_resize(pixels)
        if self.wrist_root is not None:
            wrist_path=episode_directory(self.wrist_root,ep)/'wrist.h5'
            unique,inverse=np.unique(indices,return_inverse=True)
            with h5py.File(wrist_path,'r') as handle:
                wrist=handle['rgb'][unique.tolist()][inverse]
            wrist=pad_resize(torch.from_numpy(wrist).permute(0,3,1,2))
            images=torch.stack((images,wrist),dim=1)
        sample=dict(features=images,actions=torch.from_numpy(normalize(targets,self.manifest['normalization']).astype('float32')),
            valid=torch.ones(len(targets),dtype=torch.bool),image_valid=torch.ones(len(indices),dtype=torch.bool),
            text=torch.from_numpy(self.text[ep['task']-1].copy()),episode=f"{ep['task']}:{ep['episode']}")
        if image_indices is not None:
            sample['image_indices']=image_indices
        return sample


class ICLDataset(torch.utils.data.Dataset):
    def __init__(self, root, stride=12, horizon=16, capacity=64, raw_root=None):
        self.root=Path(root)
        self.manifest=json.loads((self.root/'manifest.json').read_text())
        self.raw_root=Path(raw_root) if raw_root is not None else None
        self.sources={t['task']:t['file'] for t in self.manifest.get('tasks',[])}
        self.episodes=[e for e in self.manifest['episodes'] if e['split']=='train']
        self.by_task=defaultdict(list)
        for i,ep in enumerate(self.episodes): self.by_task[ep['task']].append(i)
        if not self.episodes or any(len(v)<2 for v in self.by_task.values()): raise ValueError('Need distinct supports per task')
        self.stride,self.horizon,self.capacity=stride,horizon,capacity
    def __len__(self): return len(self.episodes)
    def raw_path(self,ep):
        if self.raw_root is not None:
            relative=ep.get('source') or self.sources.get(ep['task'])
            if not relative: raise ValueError('Manifest lacks a relative raw source identity')
            return self.raw_root/Path(relative.replace('\\','/'))
        path=Path(ep['raw_file'])
        if not path.exists(): raise FileNotFoundError('Raw source moved; supply --raw-root without editing manifest')
        return path
    def segment(self, ep, phase):
        with h5py.File(self.raw_path(ep),'r') as handle:
            group=handle['data'][ep['episode']]
            actions,proprio=convert_fields(group['actions'][:],group['obs/ee_pos'][:],group['obs/ee_ori'][:],group['obs/gripper_states'][:])
            # Official Gen next-action alignment applies identically to both segments.
            shifted=actions[1:]
            indices=sample_indices(len(shifted),self.stride,phase)
            indices,targets=terminal_sample(shifted,indices,len(actions)-1,self.horizon)
            if len(indices)>self.capacity: raise ValueError('Segment capacity exceeded')
            images=read_images(group,indices,['agentview_rgb','eye_in_hand_rgb'],flip=True)
            stats=self.manifest['bpp_normalization']
            return images,torch.from_numpy(normalize(targets,stats['action']).astype('float32')),torch.from_numpy(normalize(proprio[indices],stats['proprio']).astype('float32'))
    def __getitem__(self, draw):
        index,seed=draw if isinstance(draw,tuple) else (draw,draw+1)
        rng=torch.Generator().manual_seed(seed)
        ep=self.episodes[index]
        candidates=[i for i in self.by_task[ep['task']] if i!=index]
        support=self.episodes[candidates[int(torch.randint(len(candidates),(),generator=rng))]]
        phase=int(torch.randint(self.stride,(),generator=rng))
        images,actions,proprio=self.segment(ep,phase)
        demo,demo_actions,demo_proprio=self.segment(support,phase)
        return dict(features=images,actions=actions,query_proprio=proprio,
            valid=torch.ones(len(images),dtype=torch.bool),image_valid=torch.ones(len(images),dtype=torch.bool),
            demo=demo,demo_actions=demo_actions,demo_proprio=demo_proprio,demo_valid=torch.ones(len(demo),dtype=torch.bool),
            episode=ep['id'],support=support['id'])
