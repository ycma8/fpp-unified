"""Exact block-causal SDPA with frame boundaries and broadcast padding masks."""
import torch
import torch.nn.functional as F


def block_causal_sdpa(prefix_tokens, frame_tokens, prefix_valid=None, tile=1024):
    if prefix_tokens < 0 or frame_tokens < 1 or tile < 1:
        raise ValueError('Invalid attention geometry')
    masks = {}

    def attention(q, k, v, block_mask=None):
        length = q.shape[-2]
        key = (length, k.shape[-2], q.device)
        if key not in masks:
            if prefix_valid is None:
                masks[key] = None
            else:
                valid = torch.cat((prefix_valid, torch.ones((q.shape[0], k.shape[-2]-prefix_tokens),
                    device=q.device, dtype=torch.bool)), dim=1)
                masks[key] = valid[:, None, None, :]
        key_mask = masks[key]
        outputs = []
        # Every query in one frame reads identical keys, so no square causal
        # mask is needed. Unpadded inputs can use Flash SDPA.
        groups = [(0, prefix_tokens, prefix_tokens)] if prefix_tokens else []
        groups += [(start, min(start+frame_tokens, length), min(start+frame_tokens, k.shape[-2]))
                   for start in range(prefix_tokens, length, frame_tokens)]
        for first, end, limit in groups:
            mask = None if key_mask is None else key_mask[..., :limit]
            for start in range(first, end, tile):
                outputs.append(F.scaled_dot_product_attention(q[..., start:min(start+tile,end), :],
                    k[..., :limit, :], v[..., :limit, :], attn_mask=mask))
        return torch.cat(outputs, dim=-2)
    return attention
