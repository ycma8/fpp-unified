"""One temporal sampler for Mem observations and both ICL segments."""
import numpy as np
import torch


def sample_indices(length, stride, phase):
    if length < 1 or stride < 1 or not 0 <= phase < stride:
        raise ValueError('Invalid length/stride/phase')
    return np.arange(min(phase,length-1),length,stride)


def targets_at(actions, indices, horizon):
    offsets=np.minimum(indices[:,None]+np.arange(horizon),len(actions)-1)
    return actions[offsets]


def terminal_sample(actions, indices, last_observation, horizon):
    targets=targets_at(actions,indices,horizon)
    targets=np.concatenate((targets,np.repeat(actions[-1:][None],horizon,axis=1)))
    return np.append(indices,last_observation),targets


class DrawSampler(torch.utils.data.Sampler):
    """Stateless optimizer-step draws; resuming does not depend on worker RNG."""
    def __init__(self, count, steps, batch, seed, start=0):
        self.count,self.steps,self.batch,self.seed,self.start=count,steps,batch,seed,start
    def __iter__(self):
        for step in range(self.start,self.steps):
            rng=torch.Generator().manual_seed(self.seed+step*104729)
            indices=torch.randint(self.count,(self.batch,),generator=rng).tolist()
            yield [(index,self.seed+step*self.batch+slot+1) for slot,index in enumerate(indices)]
    def __len__(self): return self.steps-self.start


def keep_samples(samples):
    return samples


def pack_samples(samples, suite):
    length=max(max(len(s['valid']),len(s.get('demo',[]))) for s in samples)
    out={}
    sequence=['features','actions','valid','image_valid']
    if suite=='icl': sequence+=['demo','demo_actions','demo_proprio','demo_valid','query_proprio']
    compact_images='image_indices' in samples[0]
    if compact_images:
        sequence.append('image_indices')
        encoded_length=max(len(s['features']) for s in samples)
    for key in sequence:
        first=samples[0][key]
        size=encoded_length if compact_images and key in ('features','image_valid') else length
        out[key]=torch.zeros((len(samples),size,*first.shape[1:]),dtype=first.dtype,pin_memory=first.is_pinned())
        for i,sample in enumerate(samples): out[key][i,:len(sample[key])]=sample[key]
    if suite=='mem':
        out['text']=torch.stack([s['text'] for s in samples])
        if samples[0]['text'].is_pinned(): out['text']=out['text'].pin_memory()
    return out


def microbatch_groups(samples, suite, token_budget=27000, maximum=4, demo_tokens=409, query_tokens=393,
                      mem_tokens=196):
    """Sort only within the effective batch, preserving its complete loss."""
    def length(s): return max(len(s['valid']),len(s.get('demo',[])))
    ordered=sorted(samples,key=length)
    groups=[]
    while ordered:
        group=[]
        while ordered and len(group)<maximum:
            candidate=group+[ordered[0]]
            tokens=max(length(s) for s in candidate)*len(candidate)*(mem_tokens if suite=='mem' else demo_tokens+query_tokens)
            if group and tokens>token_budget: break
            group.append(ordered.pop(0))
        groups.append(group)
    return groups


def target_weight(valid_count, total_count):
    if valid_count<1 or total_count<valid_count: raise ValueError('Empty/invalid objective')
    return valid_count/total_count
