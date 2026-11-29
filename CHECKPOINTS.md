# Policy checkpoints

The [FPP model repository on Hugging Face](https://huggingface.co/ycmamyc/fpp-unified) is the distribution location for the three checkpoints below. All results use the exponential moving average at 20,000 optimizer updates. Select it with `--weights ema`.

- **LIBERO-Mem, external camera** · [Checkpoint file](https://huggingface.co/ycmamyc/fpp-unified/blob/main/mem-single/step_020000.pt)
  - SHA-256 `4cafbe0b550166cf46ae8d365a9ed4b4c8f11a515fdcb580df7698fadeb4b6d5`
- **LIBERO-Mem, external and wrist cameras** · [Checkpoint file](https://huggingface.co/ycmamyc/fpp-unified/blob/main/mem-dual/step_020000.pt)
  - SHA-256 `854477f8c423d7f281fdabecca0f0021a1110e218c2517f8fd48676356824a47`
- **LIBERO-Gen Spatial Combination, 2× learning rate** · [Checkpoint file](https://huggingface.co/ycmamyc/fpp-unified/blob/main/gen/step_020000.pt)
  - SHA-256 `90ec694c94c8b35a38c9e3c048506994c723ffb1bf48ffaf7b1b338a758c7242`
  - All four demonstration conditions use this checkpoint.

See the [evaluation quickstart](docs/usage.md) for download commands, local paths, and simulator setup.

## Vision backbone

Download `model.safetensors` from the [pinned timm DINOv3 ViT-B/16 release](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m/tree/c6a5fb7d12bbd3cf3b0079253141c3332aaed7da) to `models/dinov3/model.safetensors`. The exact revision and SHA-256 are recorded in [backbone.json](provenance/backbone.json).
