import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from fpp.ema import ModelEMA, select_weights
from fpp.sampling import DrawSampler, sample_indices, target_weight, pack_samples, microbatch_groups
from fpp.training import recipe, learning_rate, initialize_optimizer, build_config
from fpp.datasets import ICLDataset


def test_schedule_is_exactly20k_for_both_models():
    spec=recipe()
    assert spec['steps']==20000 and spec['effective_batch']==8 and spec['history_stride']==12
    assert learning_rate(500,spec)==pytest.approx(spec['learning_rate'])
    assert learning_rate(20000,spec)==pytest.approx(spec['learning_rate']*.1)
    for suite in ['mem','icl']:
        cfg=build_config(suite,spec)
        assert cfg['training_steps']==20000 and cfg['max_steps']==64 and cfg['horizon']==16
    icl=build_config('icl',spec)
    assert icl['demo_frames']==icl['max_steps']
    assert icl['demo_chunk_size']==icl['horizon']
    assert icl['demo_full_patches'] and icl['query_wrist_pool']=='full'


def test_accumulated_gradient_matches_complete_valid_target_mean():
    model=torch.nn.Linear(3,2,bias=False)
    x=torch.randn(7,3);y=torch.randn(7,2)
    ((model(x)-y)**2).mean().backward();expected=model.weight.grad.clone()
    model.zero_grad(set_to_none=True)
    for ids in [slice(0,2),slice(2,7)]:
        loss=((model(x[ids])-y[ids])**2).mean()
        (loss*target_weight(len(x[ids]),len(x))).backward()
    torch.testing.assert_close(model.weight.grad,expected)


def test_draws_resume_and_phase_determinism():
    all_draws=list(DrawSampler(861,11,8,42))
    assert len(all_draws[0])==8 and list(DrawSampler(861,11,8,42,start=7))==all_draws[7:]
    assert all(np.all(np.diff(sample_indices(63,12,p))==12) for p in range(12))


def test_adam_preallocation_does_not_change_initial_state():
    model=torch.nn.Linear(3,2)
    before={k:v.clone() for k,v in model.state_dict().items()}
    optimizer=initialize_optimizer(model,1e-4,recipe(),torch.device('cpu'))
    for k,v in model.state_dict().items(): torch.testing.assert_close(v,before[k],rtol=0,atol=0)
    for state in optimizer.state.values():
        assert state['step']==0 and state['exp_avg'].count_nonzero()==0


def test_ema_one_update_per_optimizer_step_and_resume():
    model=torch.nn.Linear(3,2);ema=ModelEMA(.9,0)
    ema.update(model,1)
    with torch.no_grad(): model.weight.add_(1)
    expected=ema.model['weight']*.9+model.weight*.1
    ema.update(model,2)
    torch.testing.assert_close(ema.model['weight'],expected)
    restored=ModelEMA(.9,0);restored.load_state_dict(ema.state_dict(),model)
    torch.testing.assert_close(select_weights(dict(step=2,model=model.state_dict(),ema=restored.state_dict()),'ema')['weight'],expected)
    with pytest.raises(ValueError): restored.update(model,4)


def test_icl_segments_use_same_phase_stride_layout_and_horizon(tmp_path):
    n=31
    with h5py.File(tmp_path/'data.hdf5','w') as h:
        for i in range(2):
            g=h.create_group(f'data/demo_{i}')
            actions=np.zeros((n,7),dtype='float32');actions[:,0]=np.arange(n)
            g['actions']=actions
            for key,width in [('ee_pos',3),('ee_ori',3),('gripper_states',2)]:
                g['obs/'+key]=np.zeros((n,width),dtype='float32')
            for key in ['agentview_rgb','eye_in_hand_rgb']:
                g['obs/'+key]=np.broadcast_to(np.arange(n,dtype='uint8')[:,None,None,None],(n,4,4,3))
    norm=lambda width:dict(center=[0]*width,scale=[1]*width)
    m=dict(episodes=[dict(id=str(i),task='task',split='train',episode=f'demo_{i}',raw_file=str(tmp_path/'data.hdf5'),length=n-1) for i in range(2)],
        bpp_normalization=dict(action=norm(10),proprio=norm(11)))
    (tmp_path/'manifest.json').write_text(json.dumps(m))
    s=ICLDataset(tmp_path)[(0,42)]
    query=s['features'][:,0,0,100,100].float();demo=s['demo'][:,0,0,100,100].float()
    torch.testing.assert_close(query,demo)
    torch.testing.assert_close(s['actions'][:-1,0,0],query[:-1]+1)
    torch.testing.assert_close(s['actions'],s['demo_actions'])
    assert s['actions'].shape[1]==16 and query[-1]==30
    batch=pack_samples([s],'icl')
    assert batch['demo'].shape[1]==batch['features'].shape[1]


def test_capacity_padding_does_not_enter_valid_loss():
    def sample(n): return dict(features=torch.zeros(n,3,4,4,dtype=torch.uint8),actions=torch.zeros(n,16,7),valid=torch.ones(n,dtype=torch.bool),image_valid=torch.ones(n,dtype=torch.bool),text=torch.zeros(512))
    samples=[sample(10),sample(20),sample(30),sample(40)]
    groups=microbatch_groups(samples,'mem',token_budget=10000)
    assert sum(len(g) for g in groups)==4
    for group in groups:
        batch=pack_samples(group,'mem')
        assert batch['valid'].sum()==sum(len(s['features']) for s in group)
