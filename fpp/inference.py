"""Load either model with explicit EMA/raw weights; flow sampling is unchanged."""
import torch

from fpp_libero_mem.prefix_model import PrefixPatchDiT
from fpp_libero_gen.model import VideoPrefixFPP
from .ema import select_weights


def load_model(checkpoint,device='cuda',weights='ema',attention_backend=None):
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    config=dict(saved['config'])
    if attention_backend is not None:
        if attention_backend not in ['sdpa','flex']: raise ValueError('Unknown attention backend')
        config['attention_backend']=attention_backend
    model=(PrefixPatchDiT(config) if saved['suite']=='mem' else VideoPrefixFPP(config))
    model.load_state_dict(select_weights(saved,weights))
    return model.to(device).eval(),saved
