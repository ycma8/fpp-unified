"""On-demand HDF5 frames and bounded, frozen GPU image encoding."""
from pathlib import Path
import hashlib

import h5py
import numpy as np
import torch

from .data import pad_resize


def phase_indices(length, stride):
    if length < 1 or stride < 1:
        raise ValueError('Length and stride must be positive')
    phase = int(torch.randint(min(length, stride), ()).item())
    return np.arange(phase, length, stride)


def read_images(group, indices, cameras, flip=False):
    # h5py requires strictly increasing indices; restore duplicates (e.g. EOE).
    unique, inverse = np.unique(indices, return_inverse=True)
    views = []
    for camera in cameras:
        pixels = group['obs'][camera][unique.tolist()][inverse]
        if flip:
            pixels = pixels[:, ::-1]
        pixels = torch.from_numpy(np.ascontiguousarray(pixels)).permute(0, 3, 1, 2)
        views.append(pad_resize(pixels))
    return torch.stack(views, dim=1)


def checkpoint_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


class OnlineEncoder:
    def __init__(self, manifest, checkpoint, device, microbatch=8, model=None):
        if microbatch < 1:
            raise ValueError('Image microbatch must be positive')
        self.device, self.microbatch = torch.device(device), microbatch
        if model is None:
            import timm
            if checkpoint is None:
                raise ValueError('Online images require --dino-checkpoint')
            if checkpoint_digest(checkpoint) != manifest['dino_checkpoint_sha256']:
                raise ValueError('DINO checkpoint differs from manifest')
            with torch.random.fork_rng(devices=[]):
                model = timm.create_model(manifest['dino_model'], pretrained=False,
                    checkpoint_path=str(checkpoint), dynamic_img_size=True)
        self.model = model.eval().requires_grad_(False).to(self.device)
        self.mean = torch.tensor([.485, .456, .406], device=self.device)[None, :, None, None]
        self.std = torch.tensor([.229, .224, .225], device=self.device)[None, :, None, None]
        self.copy_stream = torch.cuda.Stream(device=self.device) if self.device.type == 'cuda' else None

    @torch.no_grad()
    def encode(self, images, valid):
        # Images stay on host until their microbatch is needed. Padded frames
        # never visit DINO. no_grad (not inference_mode) permits policy backward.
        leading = images.shape[:-3]
        mask = valid
        while mask.ndim < len(leading):
            mask = mask.unsqueeze(-1)
        selected = mask.expand(leading).reshape(-1).nonzero().flatten().tolist()
        pixels = images.reshape(-1, *images.shape[-3:])
        # Contiguous slices preserve DataLoader's pinned CPU storage.
        spans = []
        for index in selected:
            if spans and index == spans[-1][1]:
                spans[-1][1] += 1
            else:
                spans.append([index, index+1])
        chunks = [(start, min(start+self.microbatch, end)) for first, end in spans
                  for start in range(first, end, self.microbatch)]
        if not chunks:
            raise ValueError('No real images in batch')
        def transfer(bounds):
            first, end = bounds
            if self.copy_stream is None:
                return pixels[first:end].to(self.device)
            with torch.cuda.stream(self.copy_stream):
                return pixels[first:end].to(self.device, non_blocking=True)
        pending = transfer(chunks[0])
        result = None
        for number, (first, end) in enumerate(chunks):
            if self.copy_stream is not None:
                current = torch.cuda.current_stream(self.device)
                current.wait_stream(self.copy_stream)
                pending.record_stream(current)
            chunk = pending
            if number+1 < len(chunks):
                pending = transfer(chunks[number+1])
            chunk = chunk.float()
            with torch.autocast(self.device.type, dtype=torch.bfloat16,
                                enabled=self.device.type == 'cuda'):
                output = self.model.forward_features((chunk / 255 - self.mean) / self.std)
                # Match the released cache's FP16 storage boundary.
                output = output[:, self.model.num_prefix_tokens:].to(torch.float16)
            if result is None:
                result = output.new_zeros((len(pixels), *output.shape[1:]))
            result[first:end] = output
        return result.reshape(*leading, *result.shape[1:])

    def __call__(self, batch):
        batch = dict(batch)
        batch['features'] = self.encode(batch['features'], batch.pop('image_valid'))
        image_indices = batch.pop('image_indices', None)
        if image_indices is not None:
            features = batch['features']
            indices = image_indices.to(features.device, non_blocking=True)
            # Repeat the frozen image embedding; each copy gets its own time position.
            indices = indices[(...,) + (None,) * (features.ndim - 2)].expand(-1, -1, *features.shape[2:])
            batch['features'] = features.gather(1, indices)
        if 'demo' in batch:
            valid = batch.get('demo_valid', torch.ones(batch['demo'].shape[:2], dtype=torch.bool))
            batch['demo'] = self.encode(batch['demo'], valid)
        return batch
