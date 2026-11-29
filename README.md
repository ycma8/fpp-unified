# FPP: Full-History Patch Policy

FPP is a shared PyTorch implementation for long-horizon memory on LIBERO-Mem and one-demonstration imitation on LIBERO-Gen Spatial Combination.

[Paper (PDF)](docs/paper.pdf) · [Project page](docs/index.md) · [Model weights](#model-weights) · [Datasets](#datasets) · [Evaluation quickstart](docs/usage.md)

![FPP architecture. Mem and Gen condition a block-causal Transformer on task text or a demonstration. A flow-matching head predicts the next action chunk from the current context.](docs/architecture.png)

## Method

A frozen DINOv3 encoder retains all spatial patches from each sampled camera view. A block-causal Transformer attends to a fixed conditioning prefix and the sampled execution history. A flow-matching action head predicts the next 10 controls. At 20 Hz, the policy executes five controls before replanning.

- **LIBERO-Mem.** A task instruction conditions the policy. The policy reads third-person RGB or third-person and wrist RGB. A terminal hold rule emits stationary controls after a sustained hold.
- **LIBERO-Gen.** A complete sensorimotor demonstration conditions the policy. Demonstration observations and actions form the prefix, and the action loss supervises only the execution segment.

## Results

- **LIBERO-Mem, third-person RGB.** Strict success is **61.5% (123/200)** with full history, 7.0% with one second of history, and 0% with only the current observation.
- **LIBERO-Mem, third-person and wrist RGB.** Strict success is **62.0% (124/200)** with full history, 5.0% with one second of history, and 0% with only the current observation.
- **LIBERO-Gen Spatial Combination.** Success is **79.4% (397/500)** with the matched demonstration, 79.8% with another demonstration of the same task, 62.0% with time-shifted demonstration action chunks, and 4.6% with a wrong-task demonstration.

Evaluations use 20,000-update EMA checkpoints. Mem strict success requires ordered subgoal completion without overshoot and a true final success predicate. Gen scores the target task with the benchmark reward. Each context intervention uses the same weights and initial states as its matched control.

## Model weights

- [LIBERO-Mem, third-person RGB](https://huggingface.co/ycmamyc/fpp-unified/blob/main/mem-single/step_020000.pt)
- [LIBERO-Mem, third-person and wrist RGB](https://huggingface.co/ycmamyc/fpp-unified/blob/main/mem-dual/step_020000.pt)
- [LIBERO-Gen Spatial Combination](https://huggingface.co/ycmamyc/fpp-unified/blob/main/gen/step_020000.pt)

[Checkpoint checksums and DINOv3 backbone](CHECKPOINTS.md)

## Datasets

- **LIBERO-Mem.** [RGB/action demonstrations](https://huggingface.co/datasets/libero-mem/LIBERO-Mem) and [evaluation initial states](https://huggingface.co/datasets/libero-mem/LIBERO-Mem-Raw).
- **LIBERO-Gen.** [Spatial Combination demonstrations](https://huggingface.co/datasets/austinpatel/libero_gen_spatial_combination_hdf5).

## Citation and license

To cite the FPP paper, use the following BibTeX entry.

```bibtex
@unpublished{ma2026fpp,
  author = {Ma, Yuchi},
  title  = {A Shared Patch-History Architecture for Robot Memory and In-Context Imitation},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/ycma8/fpp-unified/blob/main/docs/paper.pdf}
}
```

See the [machine-readable citation](CITATION.cff), [MIT license](LICENSE), and [third-party notices](THIRD_PARTY_NOTICES.md).
