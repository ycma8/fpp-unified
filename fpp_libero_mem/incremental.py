"""Inference-only cache for the block-causal visual encoder; no new weights."""
from collections import deque

import torch
import torch.nn.functional as F


class VisualKVCache:
    def __init__(self, model, history_frames=None):
        self.encoder = model.visual
        if history_frames is not None and not 1 <= history_frames <= self.encoder.max_steps:
            raise ValueError('History window must fit in the encoder capacity')
        self.history_frames = history_frames
        self.reset()

    def reset(self):
        self.frames = deque(maxlen=self.history_frames) if self.history_frames is not None else None
        self.window_start = 0
        self._reset_cache()

    def _reset_cache(self):
        self.layers = None
        self.prefix = None
        self.step = 0

    @torch.no_grad()
    def encode(self, features, text):
        if self.frames is None:
            return self._encode_frame(features, text)
        if len(self.frames) < self.history_frames:
            self.frames.append(features)
            return self._encode_frame(features, text)

        # A retained hidden state can already contain information about dropped
        # observations. Recompute every layer from the retained DINO features.
        self.frames.append(features)
        self.window_start += 1
        self._reset_cache()
        for frame in self.frames:
            memory = self._encode_frame(frame, text)
        return memory

    def _encode_frame(self, features, text):
        e = self.encoder
        if e.training:
            raise RuntimeError('KV caching requires eval mode')
        b, tokens, _ = features.shape
        position = self.window_start + self.step
        if tokens != e.tokens_per_time or position >= e.max_steps:
            raise ValueError('Invalid frame or full history capacity exceeded')
        x = e.input_projection(e.input_norm(features))
        if getattr(e, 'temporal_rope', False):
            camera = e.camera[:, None].expand(-1, e.patches_per_camera, -1).flatten(0, 1)
            if hasattr(e, 'spatial_position'):
                camera = (e.camera[:, None] + e.spatial_position[None]).flatten(0, 1)
            x = x + camera.to(x.dtype)[None]
        else:
            positions = (e.camera[:, None] + e.spatial_position[None]).flatten(0, 1)
            x = x + positions.to(x.dtype)[None] + e.time_position[position].to(x.dtype)[None, None]
        first = self.step == 0
        if first:
            prefix = e.condition(text).unsqueeze(1) + e.condition_type
            x = torch.cat((prefix.to(x.dtype), x), 1)
            self.layers = []
        length = 1 + (self.step + 1) * tokens
        for i, block in enumerate(e.blocks):
            q, k, v = block.qkv(block.norm_attention(x)).view(
                b, x.shape[1], 3, block.heads, x.shape[-1] // block.heads
            ).permute(2, 0, 3, 1, 4).unbind(0)
            if getattr(e, 'temporal_rope', False):
                temporal_positions = torch.full(
                    (x.shape[1],), position, device=x.device, dtype=torch.long)
                if first:
                    temporal_positions[0] = 0
                q = block.apply_rope(q, temporal_positions)
                k = block.apply_rope(k, temporal_positions)
            if first:
                capacity = e.max_steps if self.history_frames is None else self.history_frames
                shape = (b, block.heads, 1 + capacity * tokens, k.shape[-1])
                kc, vc = torch.empty(shape, device=k.device, dtype=k.dtype), torch.empty(shape, device=v.device, dtype=v.dtype)
                self.layers.append((kc, vc))
                begin = 0
            else:
                kc, vc = self.layers[i]
                begin = 1 + self.step * tokens
            kc[:, :, begin:length].copy_(k)
            vc[:, :, begin:length].copy_(v)
            if first:
                # Prefix reads itself only; the whole first frame reads prefix
                # and ALL same-time patches. No triangular patch mask.
                prefix_y = F.scaled_dot_product_attention(q[:, :, :1], k[:, :, :1], v[:, :, :1])
                frame_y = F.scaled_dot_product_attention(q[:, :, 1:], k, v)
                y = torch.cat((prefix_y, frame_y), 2)
            else:
                y = F.scaled_dot_product_attention(q, kc[:, :, :length], vc[:, :, :length])
            x = x + block.projection(y.transpose(1, 2).reshape_as(x))
            x = x + block.ffn(block.norm_ffn(x))
        x = e.output_norm(x)
        if first:
            self.prefix = x[:, :1].clone()
            memory = x
        else:
            memory = torch.cat((self.prefix, x), 1)
        self.step += 1
        return memory
