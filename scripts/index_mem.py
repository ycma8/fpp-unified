"""Index all official train/val episodes without downloading unused modalities."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import h5py
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fpp.range_io import RemoteHDF5


def index_task(job):
    source,task,records,root,proxy=job
    number=int(re.search(r'SCENE1_(\d+)_',task['path']).group(1))
    url=f"https://huggingface.co/datasets/{source['repository']}/resolve/{source['revision']}/{task['path']}?download=true"
    root=Path(root);marker=root/f'index/task_{number:02d}.json'
    if marker.exists(): return json.loads(marker.read_text())
    stream=RemoteHDF5(url,task['bytes'],root/f'metadata/task_{number:02d}',proxy)
    output=[]
    with h5py.File(stream,'r') as handle:
        for ep in records:
            group=handle['data'][ep['episode']]
            images=group['obs/agentview_rgb'];actions=np.asarray(group['actions'],dtype='float32')
            if images.chunks is not None or images.compression is not None or images.id.get_offset() is None:
                raise ValueError('RGB source must be contiguous uncompressed; use full-file fallback otherwise')
            if images.shape!=(len(actions),256,256,3) or actions.shape[1]!=7 or not np.isfinite(actions).all():
                raise ValueError('Invalid raw episode')
            actions[actions[:,-1]==0,-1]=-1
            directory=root/f'episodes/task_{number:02d}/{ep["episode"]}'
            directory.mkdir(parents=True,exist_ok=True)
            np.save(directory/'actions.npy',actions)
            output.append(dict(task=number,episode=ep['episode'],split=ep['split'],length=len(actions),
                cache=str(directory.relative_to(root)),rgb_file=str((directory/'rgb.bin').resolve()),
                source_url=url,source_bytes=task['bytes'],source_sha256=task['sha256'],
                rgb_offset=images.id.get_offset(),rgb_bytes=images.id.get_storage_size(),rgb_shape=list(images.shape)))
    marker.parent.mkdir(parents=True,exist_ok=True)
    marker.write_text(json.dumps(output,indent=2))
    print(json.dumps(dict(task=number,indexed=len(output))),flush=True)
    return output


def main(a):
    root=a.output.resolve();root.mkdir(parents=True,exist_ok=True)
    repo=Path(__file__).resolve().parents[1]
    source=json.loads((repo/'provenance/mem-sources.json').read_text())['datasets'][0]
    split=json.loads((repo/'provenance/mem-split.json').read_text())
    jobs=[]
    for task in source['files']:
        number=int(re.search(r'SCENE1_(\d+)_',task['path']).group(1))
        jobs.append((source,task,[e for e in split['episodes'] if e['task']==number],str(root),a.proxy))
    episodes=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for future in as_completed([pool.submit(index_task,j) for j in jobs]): episodes.extend(future.result())
    episodes.sort(key=lambda e:(e['task'],int(e['episode'].split('_')[-1])))
    if len([e for e in episodes if e['split']=='train'])!=861 or len(episodes)!=961:
        raise ValueError('Official split incomplete')
    train=[np.load(root/e['cache']/'actions.npy') for e in episodes if e['split']=='train']
    low=np.min([v.min(0) for v in train],0);high=np.max([v.max(0) for v in train],0)
    constant=high-low<1e-8
    backbone=json.loads((repo/'provenance/backbone.json').read_text())
    # Both repositories pin the same model file digest.
    dino=json.loads((repo/'provenance/icl-sources.json').read_text())
    manifest=dict(schema='fpp_unified_mem_v1',suite='mem',image_loading='online',partial_data=False,
        camera_keys=['agentview_rgb'],history_stride=12,max_observations=max(math.ceil(e['length']/12)+1 for e in episodes),
        episodes=episodes,normalization=dict(center=((low+high)/2).tolist(),scale=np.where(constant,1,(high-low)/2).tolist(),constant=constant.tolist()),
        dino_model=dino['dino_model'],dino_checkpoint_sha256=dino['dino_checkpoint_sha256'],
        source=source,range_cache='Raw RGB only; no feature cache; source range/size checked over HTTPS',proxy=a.proxy)
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(dict(manifest=str(root/'manifest.json'),train=861,val=100)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=8);p.add_argument('--proxy',default='http://127.0.0.1:7890')
    main(p.parse_args())
