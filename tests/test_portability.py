import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from fpp.datasets import MemDataset, ICLDataset, episode_directory


def test_relocate_mem_cache_without_changing_manifest_hash(tmp_path):
    folder=tmp_path/'episodes/task_01/demo_1';folder.mkdir(parents=True)
    actions=np.zeros((4,7),dtype='float32');np.save(folder/'actions.npy',actions)
    pixels=np.full((4,4,4,3),51,dtype='uint8');pixels.tofile(folder/'rgb.bin')
    np.save(tmp_path/'text.npy',np.zeros((10,512),dtype='float32'))
    ep=dict(task=1,episode='demo_1',split='train',cache='episodes\\task_01\\demo_1',
        rgb_file='Z:\\old-host\\data\\rgb.bin',rgb_shape=list(pixels.shape),rgb_bytes=pixels.nbytes,
        rgb_offset=0,source_bytes=pixels.nbytes,source_url='https://invalid.example/?fixture=true')
    manifest=dict(episodes=[ep],normalization=dict(center=[0]*7,scale=[1]*7,constant=[False]*7))
    path=tmp_path/'manifest.json';path.write_text(json.dumps(manifest))
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    assert episode_directory(tmp_path,ep)==folder
    sample=MemDataset(tmp_path)[(0,42)]
    assert sample['features'].shape[0]==2 and sample['features'][0,0,100,100]==51
    assert hashlib.sha256(path.read_bytes()).hexdigest()==before


def test_icl_raw_root_override_preserves_data_identity(tmp_path):
    raw=tmp_path/'raw/demonstration_data/view';raw.mkdir(parents=True)
    with h5py.File(raw/'task_demo.hdf5','w') as h:
        for i in range(2):
            g=h.create_group(f'data/demo_{i}');g['actions']=np.zeros((4,7),dtype='float32')
            for key,width in [('ee_pos',3),('ee_ori',3),('gripper_states',2)]: g['obs/'+key]=np.zeros((4,width),dtype='float32')
            for key in ['agentview_rgb','eye_in_hand_rgb']: g['obs/'+key]=np.zeros((4,4,4,3),dtype='uint8')
    norm=lambda d:dict(center=[0]*d,scale=[1]*d)
    m=dict(tasks=[dict(task='task',file='demonstration_data\\view\\task_demo.hdf5')],
        episodes=[dict(id=str(i),task='task',episode=f'demo_{i}',split='train',raw_file='Z:\\old-host\\task_demo.hdf5') for i in range(2)],
        bpp_normalization=dict(action=norm(10),proprio=norm(11)))
    path=tmp_path/'manifest.json';path.write_text(json.dumps(m));before=path.read_bytes()
    dataset=ICLDataset(tmp_path,raw_root=tmp_path/'raw')
    sample=dataset[(0,42)]
    assert sample['features'].shape[1]==2 and sample['demo'].shape[1]==2
    assert path.read_bytes()==before
