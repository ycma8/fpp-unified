# Training and evaluation

## Evaluation quickstart

Run these commands from the repository root. Use Python 3.10 or later and install PyTorch 2.5 or later for your device. In each simulator environment, install the FPP dependencies and download the pinned DINOv3 backbone.

```sh
python -m pip install -e . huggingface_hub
hf download timm/vit_base_patch16_dinov3.lvd1689m model.safetensors \
  --revision c6a5fb7d12bbd3cf3b0079253141c3332aaed7da --local-dir models/dinov3
```

Download only the policies you plan to evaluate. If the weight repository requires authentication, run `hf auth login` with an account that has access. The [checkpoint checksums](../CHECKPOINTS.md) and [backbone provenance](../provenance/backbone.json) identify the exact files.

```sh
hf download ycmamyc/fpp-unified mem-single/step_020000.pt --local-dir checkpoints
hf download ycmamyc/fpp-unified mem-dual/step_020000.pt --local-dir checkpoints
hf download ycmamyc/fpp-unified gen/step_020000.pt --local-dir checkpoints
```

### LIBERO-Mem

Install [LIBERO-Mem](https://github.com/libero-mem/libero-mem) at revision `0eee0defa4024e51511b6e15a79f30e9620209de` and configure its benchmark assets and renderer. Prepare the frozen task embeddings, data manifest, and trial plan. The preparation script verifies the 200 held-out trials against the [fixed test split](../provenance/mem-evaluation.json).

```sh
python scripts/restore_text_features.py --artifact provenance/frozen-text.json --output data/mem/text.npy
python scripts/index_mem.py --output data/mem --proxy ""
python scripts/prepare_mem_evaluation.py
```

Replace `/path/to/libero-mem` with the simulator checkout and run one trial to check the setup.

```sh
python evaluate_mem.py --checkpoint checkpoints/mem-single/step_020000.pt --weights ema --terminal-hold \
  --plan data/mem-evaluation/plan.json --data-root data/mem --allow-rebuilt-manifest \
  --bddl-root /path/to/libero-mem/libero/libero/bddl_files/libero_mem \
  --dino-checkpoint models/dinov3/model.safetensors --max-trials 1 --output outputs/eval/mem-single-smoke
```

For the dual-view policy, use `checkpoints/mem-dual/step_020000.pt` and a separate output directory. The evaluator selects its camera views from the checkpoint. For all 200 trials, omit `--max-trials 1` and use a new output directory. Add `--history-frames 5` for a one-second window or `--history-frames 1` for the current observation. Summarize paired runs with `python -m fpp_libero_mem.compare_history FULL WINDOW [WINDOW ...]`.

### LIBERO-Gen Spatial Combination

Set up the [Behavior Prompting simulator](https://github.com/real-stanford/behavior_prompting/blob/96294c35705a18823ff2c850d37fbb1e12c21d85/docs/libero.md) in a separate environment. Use Behavior Prompting revision `96294c35705a18823ff2c850d37fbb1e12c21d85` and LIBERO revision `8f1084e3132a39270c3a13ebe37270a43ece2a01`. Prepare the demonstrations once for evaluation or training.

```sh
python scripts/download_icl.py --source-manifest provenance/icl-sources.json \
  --raw-root data/libero-gen --state outputs/gen-download --stride 5 --capacity 144
python scripts/prepare_icl.py --raw-root data/libero-gen --output data/icl-stride5 \
  --stride 5 --horizon 10 --capacity 144
```

Replace `/path/to/behavior_prompting` and `/path/to/LIBERO` with the corresponding checkouts and run one trial.

```sh
python evaluate_icl.py --checkpoint checkpoints/gen/step_020000.pt --weights ema \
  --data-root data/icl-stride5 --raw-root data/libero-gen --allow-rebuilt-manifest \
  --dino-checkpoint models/dinov3/model.safetensors \
  --bpp-root /path/to/behavior_prompting --libero-root /path/to/LIBERO \
  --condition correct --tasks 1 --trials 1 --output outputs/eval/gen-correct-smoke
```

For all 500 trials, omit `--tasks 1 --trials 1` and use a new output directory. The four demonstration conditions are `correct`, `same-task-other`, `shifted-actions`, and `wrong`. Use a separate output directory for each condition. Summarize a paired comparison with `python -m fpp_libero_gen.compare_prompts CORRECT CONTROL`.

Both evaluators default to CUDA and verify the DINOv3 checkpoint. Use `--device` to select the execution device. `--allow-rebuilt-manifest` accepts manifests regenerated from the pinned sources above. With the original manifest, omit the flag to enforce the exact checkpoint manifest hash.

## Training

### LIBERO-Mem

After preparing the Mem task embeddings and manifest above, cache the training RGB and prepare the [terminal hold recipe](../configs/stride5_horizon10_terminal_hold_3s.json).

```sh
python scripts/prefetch_mem.py --data-root data/mem
python scripts/prepare_mem_terminal_hold.py --data-root data/mem \
  --base-recipe configs/stride5_horizon10_terminal_hold_3s.json --output outputs/mem-recipe.json
python train.py --suite mem --data-root data/mem --offline-data \
  --recipe-file outputs/mem-recipe.json --attention-backend sdpa \
  --dino-checkpoint models/dinov3/model.safetensors --output outputs/mem-single
```

For dual-view training, also cache the wrist RGB and add `--mem-wrist-root data/mem-wrist` to the training command. Use a separate output directory.

```sh
python scripts/prefetch_mem_wrist.py --data-root data/mem --wrist-root data/mem-wrist --endpoint https://huggingface.co
```

### LIBERO-Gen Spatial Combination

Use the prepared Gen demonstrations above and the published training recipe.

```sh
python train.py --suite icl --data-root data/icl-stride5 --raw-root data/libero-gen \
  --recipe-file configs/stride5_horizon10_lr2x.json \
  --dino-checkpoint models/dinov3/model.safetensors --output outputs/gen
```
