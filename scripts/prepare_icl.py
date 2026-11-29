"""Build splits and train-only normalization without extracting image features."""
import argparse
import sys
import json
import math
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import h5py
import numpy as np

from fpp_libero_gen.data import SPLITS
from fpp_libero_gen.online import fields
from fpp_libero_gen.sensorimotor import range_spec
from fpp_libero_mem.online import checkpoint_digest


def main(a):
    source = json.loads(a.source_manifest.read_text())
    records, native, action, proprio = [], [], [], []
    for task in source['tasks']:
        path = (a.raw_root/task['file']).resolve()
        if not path.exists() and a.fallback_raw_root is not None:
            path = (a.fallback_raw_root/task['file']).resolve()
        if a.allow_partial and not path.exists():
            continue
        if checkpoint_digest(path) != task['source_sha256']:
            raise ValueError(f'Raw SHA256 differs: {path}')
        split = 'train' if task['view'] in SPLITS[source['suite']]['train'] else 'test_support'
        with h5py.File(path, 'r') as handle:
            for name in handle['data']:
                g = handle['data'][name]
                n = len(g['actions'])
                if n < 2:
                    raise ValueError('Episode needs at least two observations')
                for camera in ['agentview_rgb', 'eye_in_hand_rgb']:
                    if len(g['obs'][camera]) != n:
                        raise ValueError('Image/action lengths differ')
                records.append(dict(id=f"{task['view']}/{task['task']}:{name}", task=task['task'],
                    split=split, raw_file=str(path), episode=name, length=n-1))
                if split == 'train':
                    ac, pr = fields(g)
                    for output, values in [(native, g['actions'][1:]), (action, ac), (proprio, pr)]:
                        output.append((values.min(0), values.max(0)))
    if not native:
        raise ValueError('No training data')
    def bounds(values):
        return np.min([v[0] for v in values], axis=0), np.max([v[1] for v in values], axis=0)
    low, high = bounds(native)
    constant = high-low < 1e-8
    m = dict(schema='fpp_unified_icl_v1', image_loading='online', suite=source['suite'],
        episodes=records, tasks=source['tasks'], partial_data=a.allow_partial,
        source_manifest_sha256=checkpoint_digest(a.source_manifest),
        dino_model=source['dino_model'], dino_checkpoint_sha256=source['dino_checkpoint_sha256'],
        feature_dim=768, grid_size=14, horizon=a.horizon, history_stride=a.history_stride,
        max_steps=a.capacity,
        max_chunks=a.capacity, chunk_size=a.horizon,
        normalization=dict(center=((low+high)/2).tolist(), scale=np.where(constant, 1, (high-low)/2).tolist(), constant=constant.tolist()),
        bpp_normalization=dict(action=range_spec(*bounds(action), [0,1,2]),
                               proprio=range_spec(*bounds(proprio), [0,1,2,9,10])),
        image_transform='flipud', action_offset=1, normalization_split='train only')
    if max(math.ceil(e['length']/a.history_stride)+1 for e in records)>a.capacity:
        raise ValueError('Episode exceeds unified sequence capacity')
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/'manifest.json').write_text(json.dumps(m, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-manifest', type=Path, default=Path(__file__).resolve().parents[1]/'provenance/icl-sources.json')
    p.add_argument('--raw-root', type=Path, required=True)
    p.add_argument('--fallback-raw-root', type=Path, help='Reuse existing files without copying across disks')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--history-stride', '--stride', dest='history_stride', type=int, default=12)
    p.add_argument('--horizon', type=int, default=16)
    p.add_argument('--capacity', type=int, default=64)
    p.add_argument('--allow-partial', action='store_true', help='Smoke tests only; omit missing files')
    a = p.parse_args()
    if min(a.history_stride,a.horizon,a.capacity) < 1:
        p.error('history-stride, horizon and capacity must be positive')
    main(a)
