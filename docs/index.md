---
layout: default
title: Full-History Patch Policy
---

FPP uses the same causal Transformer and flow-matching action head for long-horizon memory and one-demonstration imitation. A frozen DINOv3 encoder processes RGB frames during training. The policy retains the patch tokens of each camera.

[Paper (PDF)](paper.pdf)

## Two settings

**LIBERO-Mem.** Task text and the history of observed frames condition the policy. We evaluate an external-camera policy and an external-plus-wrist-camera policy. Both use terminal hold supervision and a stop rule based on consecutive stationary predictions.

**LIBERO-Gen Spatial Combination.** A single demonstration of the task is prepended to the execution history in the same Transformer. The demonstration includes observed actions. During training, the flow-matching loss is applied to the execution segment.

## Closed-loop simulation results

- **LIBERO-Mem, third-person RGB.** Strict success is **61.5% (123/200)** with full history, 7.0% with one second of history, and 0% with only the current observation.
- **LIBERO-Mem, third-person and wrist RGB.** Strict success is **62.0% (124/200)** with full history, 5.0% with one second of history, and 0% with only the current observation.
- **LIBERO-Gen Spatial Combination.** Success is **79.4% (397/500)** with the matched demonstration, 79.8% with another demonstration of the same task, 62.0% with time-shifted demonstration action chunks, and 4.6% with a wrong-task demonstration.

All results use 20,000-update EMA weights. Each context intervention uses the same weights and initial states as its matched control.

## Code, datasets, and weights

- [Source repository](https://github.com/ycma8/fpp-unified)
- [Training and evaluation](https://github.com/ycma8/fpp-unified/blob/main/docs/usage.md)

- [LIBERO-Mem RGB and actions](https://huggingface.co/datasets/libero-mem/LIBERO-Mem)
- [LIBERO-Mem raw initial states](https://huggingface.co/datasets/libero-mem/LIBERO-Mem-Raw)
- [LIBERO-Gen Spatial Combination](https://huggingface.co/datasets/austinpatel/libero_gen_spatial_combination_hdf5)
- [FPP policy weights](https://huggingface.co/ycmamyc/fpp-unified)
- [Pinned DINOv3 backbone weights](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m/tree/c6a5fb7d12bbd3cf3b0079253141c3332aaed7da)
