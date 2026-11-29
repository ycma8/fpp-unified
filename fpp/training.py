"""One 20K-update trainer, effective-batch accumulation, EMA, and true20K cosine."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch

from fpp_libero_mem.online import OnlineEncoder
from fpp_libero_mem.prefix_model import PrefixPatchDiT
from fpp_libero_gen.model import VideoPrefixFPP
from .datasets import MemDataset, ICLDataset, episode_directory
from .ema import ModelEMA
from .sampling import DrawSampler, keep_samples, pack_samples, microbatch_groups, target_weight

ROOT=Path(__file__).resolve().parents[1]


def recipe(path=None):
    spec=json.loads(Path(path or ROOT/'configs/shared.json').read_text())
    if min(spec['history_stride'],spec['horizon'],spec['sequence_capacity'])<1:
        raise ValueError('Positive stride, horizon and capacity required')
    if not 1<=spec['execution_horizon']<=spec['horizon']:
        raise ValueError('Execution horizon must fit the predicted chunk')
    extra_hold=spec.get('extra_terminal_hold_steps',0)
    inference_hold=spec.get('inference_hold_control_steps',0)
    if extra_hold<0 or inference_hold<0:
        raise ValueError('Terminal hold lengths must be non-negative')
    if extra_hold and (spec.get('append_eoe',True) or spec.get('extend_terminal_hold',False)):
        raise ValueError('Fixed-duration terminal padding replaces the extra terminal sample')
    return spec


def learning_rate(step, spec):
    if step<=spec['warmup_steps']:
        return spec['learning_rate']*step/spec['warmup_steps']
    progress=min(1.,(step-spec['warmup_steps'])/(spec['steps']-spec['warmup_steps']))
    return spec['learning_rate']*(spec['lr_floor']+(1-spec['lr_floor'])*.5*(1+math.cos(math.pi*progress)))


def build_config(suite,spec):
    common={key:spec[key] for key in ['visual_dim','visual_layers','visual_heads','decoder_dim','decoder_layers','decoder_heads','ffn_ratio','horizon']}
    common.update(feature_dim=768,grid_size=14,max_steps=spec['sequence_capacity'],execution_horizon=spec['execution_horizon'],
        checkpoint_visual=True,attention_backend=spec['attention_backend'],training_steps=spec['steps'])
    if suite=='mem':
        common.update(text_dim=512,cameras=spec.get('mem_cameras',1),action_dim=7,temporal_position='rope_spatial',
            append_eoe=spec.get('append_eoe',True))
        if spec.get('inference_hold_control_steps',0):
            common['inference_hold_control_steps']=spec['inference_hold_control_steps']
            for key in ('hold_arm_tolerance','hold_gripper_threshold'):
                if key in spec:
                    common[key]=spec[key]
    else:
        common.update(action_dim=10,demo_grid_size=14,demo_frames=spec['sequence_capacity'],demo_chunk_size=spec['horizon'],
            direct_demo=False,demo_full_patches=True,demo_pooling='average',
            demo_input='bpp',query_input='bpp',query_wrist_pool='full')
    return common


def set_checkpointing(model,suite,enabled):
    if suite=='mem': model.visual.checkpoint_layers=enabled
    else:
        model.visual.config['checkpoint_visual']=enabled
        if model.direct_demo:
            model.checkpoint_direct=enabled


def configure_compile(model,encoder,mode):
    """Compile only a repeated compute-heavy method and preserve checkpoint keys."""
    if mode=='image':
        encoder.model.forward_features=torch.compile(encoder.model.forward_features,dynamic=True)
    elif mode=='action':
        model.action.forward=torch.compile(model.action.forward,dynamic=True)


def initialize_optimizer(model,lr,spec,device):
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.,betas=tuple(spec['adam_betas']),
        weight_decay=spec['weight_decay'],fused=device.type=='cuda')
    # Allocate Adam state before any activation peak. lr0 and zero gradients
    # leave weights/moments unchanged; resetting counters restores a fresh Adam.
    for p in model.parameters(): p.grad=torch.zeros_like(p)
    optimizer.step()
    for state in optimizer.state.values(): state['step'].zero_()
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups: group['lr']=lr
    return optimizer


def accumulate(model,encoder,samples,suite,device,spec,budget,maximum,policy):
    mem_tokens=196*spec.get('mem_cameras',1)
    groups=microbatch_groups(samples,suite,budget,maximum,demo_tokens=393+spec['horizon'],mem_tokens=mem_tokens)
    count=sum(int(s['valid'].sum()) for s in samples)
    losses=[]
    for group in groups:
        length=max(max(len(s['valid']),len(s.get('demo',[]))) for s in group)
        per_example=length*(mem_tokens if suite=='mem' else 786+spec['horizon'])
        use_checkpoint=policy=='always' or policy=='auto' and per_example>spec['checkpoint_token_threshold']
        set_checkpointing(model,suite,use_checkpoint)
        batch=pack_samples(group,suite)
        valid_count=int(batch['valid'].sum())
        batch=encoder(batch)
        if suite=='mem' and batch['features'].ndim==5:
            batch['features']=batch['features'].flatten(2,3)
        batch={k:v.to(device,non_blocking=True) for k,v in batch.items()}
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            loss=model(**batch,action_microbatch=spec['action_microbatch'])
        weight=target_weight(valid_count,count)
        (loss*weight).backward()
        losses.append(loss.detach().float()*weight)
        del batch,loss
    return torch.stack(losses).sum(),[len(g) for g in groups],count


def atomic_json(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.partial')
    temporary.write_text(json.dumps(value,indent=2),encoding='utf-8');temporary.replace(path)


def cpu_state(value):
    if torch.is_tensor(value): return value.detach().cpu()
    if isinstance(value,dict): return {k:cpu_state(v) for k,v in value.items()}
    if isinstance(value,list): return [cpu_state(v) for v in value]
    if isinstance(value,tuple): return tuple(cpu_state(v) for v in value)
    return value


def main(a):
    recipe_file=Path(getattr(a,'recipe_file',None) or ROOT/'configs/shared.json').resolve()
    spec=recipe(recipe_file)
    if a.steps: spec['steps']=a.steps
    if spec['steps']<=spec['warmup_steps'] and a.steps: spec['warmup_steps']=min(2,max(1,spec['steps']//2))
    if min(spec['steps'],spec['effective_batch'],a.workers+1,a.save_every,a.log_every)<1: raise ValueError('Invalid counts')
    root=a.data_root.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if not a.resume and (out/'config.json').exists(): raise FileExistsError('Choose a fresh output or explicit resume')
    manifest_raw=(root/'manifest.json').read_bytes();manifest=json.loads(manifest_raw)
    data_hash=hashlib.sha256(manifest_raw).hexdigest()
    hold_statistics=spec.get('terminal_hold_statistics')
    if hold_statistics and hold_statistics['training_manifest_sha256']!=data_hash:
        raise ValueError('Regenerate the terminal hold recipe for this data manifest')
    if manifest.get('partial_data') and not a.allow_partial: raise ValueError('Refusing full training on partial/smoke data')
    if a.suite=='mem' and not a.allow_partial and len([e for e in manifest['episodes'] if e['split']=='train'])!=861:
        raise ValueError('Complete861-episode Mem training split required')
    wrist_root=getattr(a,'mem_wrist_root',None)
    if wrist_root is not None:
        if a.suite!='mem':
            raise ValueError('--mem-wrist-root is only supported by Mem')
        wrist_root=wrist_root.resolve()
        wrist_status=json.loads((wrist_root/'status.json').read_text())
        training_rows=[ep for ep in manifest['episodes'] if ep['split']=='train']
        if (wrist_status['stage']!='complete' or wrist_status['training_manifest_sha256']!=data_hash
                or wrist_status['completed_episodes']!=len(training_rows)
                or not all((episode_directory(wrist_root,ep)/'wrist.h5').is_file() for ep in training_rows)):
            raise ValueError('Wrist cache does not cover the complete matching Mem training split')
        spec['mem_cameras']=2
    torch.manual_seed(spec['seed']);device=torch.device(a.device)
    if device.type=='cuda': torch.backends.cuda.matmul.allow_tf32=True
    config=build_config(a.suite,spec)
    if a.attention_backend: config['attention_backend']=a.attention_backend
    dataset_args=(root,spec['history_stride'],spec['horizon'],spec['sequence_capacity'])
    extend_terminal_hold=spec.get('extend_terminal_hold',False)
    extra_hold=spec.get('extra_terminal_hold_steps',0)
    if (extend_terminal_hold or extra_hold) and a.suite!='mem':
        raise ValueError('The terminal hold recipe uses the Mem action space')
    if a.suite=='mem':
        dataset=MemDataset(*dataset_args,offline=getattr(a,'offline_data',False),
            extend_terminal_hold=extend_terminal_hold,extra_terminal_hold_steps=extra_hold,wrist_root=wrist_root)
    else:
        dataset=ICLDataset(*dataset_args,raw_root=a.raw_root)
    model=(PrefixPatchDiT(config) if a.suite=='mem' else VideoPrefixFPP(config)).to(device)
    image_microbatch=a.image_microbatch if a.image_microbatch is not None else spec['image_microbatch']
    encoder=OnlineEncoder(manifest,a.dino_checkpoint,device,image_microbatch)
    optimizer=initialize_optimizer(model,spec['learning_rate'],spec,device)
    ema=ModelEMA(spec['ema_decay'],spec['ema_start'])
    start=0;budget=spec['microbatch_token_budget'];maximum=spec['max_microbatch'];policy=a.checkpoint_policy
    if a.resume:
        saved=torch.load(a.resume,map_location='cpu',weights_only=True)
        if saved['recipe']!=spec or saved['data_manifest_sha256']!=data_hash or saved['suite']!=a.suite:
            raise ValueError('Resume recipe/data/suite changed')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);ema.load_state_dict(saved['ema'],model)
        start=saved['step'];budget=saved['planner']['budget'];maximum=saved['planner']['maximum'];policy=saved['planner']['policy']
        torch.set_rng_state(saved['rng']['cpu'])
        if device.type=='cuda': torch.cuda.set_rng_state(saved['rng']['cuda'],device)
    configure_compile(model,encoder,a.compile_mode)
    run=dict(suite=a.suite,recipe=spec,model=config,data_root=str(root),data_manifest_sha256=data_hash,
        train_episodes=len(dataset),seed=spec['seed'],action_generation=f"original flow matching;{spec['horizon']}-action chunk;10 Euler inference steps",
        recipe_file=str(recipe_file),recipe_file_sha256=hashlib.sha256(recipe_file.read_bytes()).hexdigest(),
        offline_data=getattr(a,'offline_data',False),validation='disabled: validation RGB is not cached; no network downloads permitted',
        optimizer_updates=spec['steps'],effective_batch=8,loss_reduction='mean over all valid action scalars in8 sampled trajectories',
        execution=dict(compile_mode=a.compile_mode,image_microbatch=image_microbatch),
        source_revision=a.source_revision,pid=os.getpid(),resume=str(a.resume) if a.resume else None)
    if wrist_root is not None:
        run['mem_wrist_root']=str(wrist_root)
    atomic_json(out/'config.json',run)
    loader_options=dict(multiprocessing_context='spawn') if a.workers else {}
    loader=torch.utils.data.DataLoader(dataset,batch_sampler=DrawSampler(len(dataset),spec['steps'],8,spec['seed'],start),
        collate_fn=keep_samples,num_workers=a.workers,pin_memory=device.type=='cuda',persistent_workers=a.workers>0,**loader_options)
    model.train();began=time.monotonic();last=time.monotonic();last_save=time.monotonic();latest_checkpoint=str(a.resume) if a.resume else None
    atomic_json(out/'status.json',dict(status='loading',step=start,total_steps=spec['steps'],pid=os.getpid(),effective_batch=8))
    try:
        for step,samples in enumerate(loader,start+1):
            loaded=time.monotonic();data_wait=loaded-last
            rng_cpu=torch.get_rng_state();rng_cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None
            for retry in range(3):
                optimizer.zero_grad(set_to_none=True)
                try:
                    loss,micros,targets=accumulate(model,encoder,samples,a.suite,device,spec,budget,maximum,policy)
                    break
                except torch.OutOfMemoryError:
                    optimizer.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
                    if retry==2: raise
                    budget=max(1000,budget//2);maximum=max(1,maximum//2);policy='always'
                    torch.set_rng_state(rng_cpu)
                    if rng_cuda is not None: torch.cuda.set_rng_state(rng_cuda,device)
                    print(json.dumps(dict(event='oom_retry',step=step,budget=budget,maximum=maximum)),flush=True)
            if not torch.isfinite(loss): raise FloatingPointError(f'Loss at {step}')
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),spec['gradient_clip'])
            if not torch.isfinite(grad): raise FloatingPointError(f'Gradient at {step}')
            lr=learning_rate(step,spec)
            for group in optimizer.param_groups: group['lr']=lr
            optimizer.step();ema.update(model,step)
            elapsed=time.monotonic()-began
            if step==start+1 or step%a.log_every==0 or step==spec['steps']:
                record=dict(step=step,loss=float(loss),grad_norm=float(grad),lr=lr,elapsed_s=elapsed,
                    seconds_per_update=elapsed/(step-start),data_wait_s=data_wait,effective_batch=8,
                    microbatches=micros,valid_observations=targets,ema_updates=ema.updates,
                    peak_vram_gb=torch.cuda.max_memory_allocated(device)/1e9 if device.type=='cuda' else None)
                with (out/'metrics.jsonl').open('a') as h: h.write(json.dumps(record)+'\n')
                print(json.dumps(record),flush=True)
                atomic_json(out/'status.json',dict(status='running',total_steps=spec['steps'],pid=os.getpid(),latest_checkpoint=latest_checkpoint,**record))
            requested=(out/'checkpoint.request').exists() or (out/'stop.request').exists()
            timed=time.monotonic()-last_save>=a.recovery_seconds
            permanent=step==1 or step%a.save_every==0 or step==spec['steps']
            if permanent or timed or requested:
                saved=dict(format='fpp_unified_v1',suite=a.suite,step=step,config=config,recipe=spec,
                    model=model.state_dict(),optimizer=optimizer.state_dict(),ema=ema.state_dict(),
                    normalization=manifest['normalization'] if a.suite=='mem' else manifest['bpp_normalization']['action'],
                    history_stride=spec['history_stride'],dino_model=manifest['dino_model'],dino_checkpoint_sha256=manifest['dino_checkpoint_sha256'],
                    data_manifest_sha256=data_hash,planner=dict(budget=budget,maximum=maximum,policy=policy),
                    source_revision=a.source_revision,
                    rng=dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None))
                target=out/f'step_{step:06d}.pt' if permanent else out/'recovery.pt';temporary=target.with_suffix('.partial')
                torch.save(cpu_state(saved),temporary);temporary.replace(target);latest_checkpoint=str(target)
                atomic_json(out/'latest.json',dict(step=step,checkpoint=latest_checkpoint))
                last_save=time.monotonic();(out/'checkpoint.request').unlink(missing_ok=True)
                if (out/'stop.request').exists():
                    (out/'stop.request').unlink()
                    atomic_json(out/'status.json',dict(status='stopped_after_checkpoint',step=step,total_steps=spec['steps'],pid=os.getpid(),latest_checkpoint=latest_checkpoint))
                    return
            last=time.monotonic()
        atomic_json(out/'status.json',dict(status='complete',step=spec['steps'],total_steps=spec['steps'],pid=os.getpid(),latest_checkpoint=latest_checkpoint))
    except BaseException as error:
        atomic_json(out/'status.json',dict(status='failed',step=locals().get('step',start),pid=os.getpid(),error=repr(error),latest_checkpoint=latest_checkpoint))
        raise


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',choices=['mem','icl'],required=True);p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--dino-checkpoint',type=Path,required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--workers',type=int,default=4)
    p.add_argument('--raw-root',type=Path,help='Relocated ICL raw HDF5 directory; original manifest remains unchanged')
    p.add_argument('--attention-backend',choices=['sdpa','flex'],help='Execution backend override; training recipe stays unchanged')
    p.add_argument('--compile-mode',choices=['eager','image','action'],default='eager')
    p.add_argument('--image-microbatch',type=int,help='Override the number of images encoded together')
    p.add_argument('--steps',type=int);p.add_argument('--resume',type=Path)
    p.add_argument('--recipe-file',type=Path,help='Immutable shared recipe for both models')
    p.add_argument('--offline-data',action='store_true',help='Read cached Mem images only; never download missing bytes')
    p.add_argument('--mem-wrist-root',type=Path,help='Complete wrist RGB cache for optional dual-camera Mem training')
    p.add_argument('--checkpoint-policy',choices=['auto','always','never'],default='auto')
    p.add_argument('--save-every',type=int,default=1000);p.add_argument('--log-every',type=int,default=10)
    p.add_argument('--recovery-seconds',type=int,default=900)
    p.add_argument('--allow-partial',action='store_true');p.add_argument('--source-revision')
    main(p.parse_args())
