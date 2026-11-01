# Technical Reference

[Project home](../README.md) · [中文](technical_reference_zh.md)

## Configuration reference

### Configuration files

| Configuration | Controls |
| --- | --- |
| [Main configuration](../configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml) | Stage boundaries, EMA and supervision settings |
| [Model configuration](../configs/DA-DPDETR/_base_/damsdet_r_paired_DAOD_r50vd.yml) | Backbone, encoder, decoders, losses and matching |
| [Optimizer configuration](../configs/DA-DPDETR/_base_/optimizer_6x.yml) | Epochs, learning rate, warm-up and AdamW |
| [Reader configuration](../configs/DA-DPDETR/_base_/rtdetr_r_DAOD_reader.yml) | Image preprocessing, augmentation and batches |
| [Dataset configuration](../configs/datasets/rbox_detection_drone-vechal_paired.yml) | Image directories, JSON files and classes |
| [Runtime configuration](../configs/runtime.yml) | Output directory, logging and snapshot frequency |

The main file inherits the base configurations. A value in the main file can override a base value; command-line `-o` options apply additional overrides.

### Network parameters

| Parameter | Current OBB value |
| --- | --- |
| Backbone | Two ResNet-50-vd streams |
| Feature strides / hidden dimension | 8, 16, 32 / 256 |
| HybridEncoder layers / FFN dimension | 1 / 1024 |
| Decoder layers / attention heads | 6 / 8 |
| Object queries / returned top detections | 300 / 300 |
| Decoder FFN dimension / dropout | 1024 / 0 |
| Denoising query setting | 100 |
| Label / box / angle noise scales | 0.5 / 1.0 / 0.03 |
| Classification / L1 / ProbIoU loss coefficients | 1 / 5 / 2 |
| Angle loss coefficient | 0.05 |
| Hungarian classification / box / IoU costs | 2 / 5 / 2 |
| Auxiliary losses / VFL | Enabled / enabled |

### Optimization and teacher parameters

| Parameter | Current OBB value |
| --- | --- |
| Optimizer / weight decay | AdamW / `1e-4` |
| Main learning rate | `1e-4` |
| Warm-up | 2,000 steps, starting factor 0.001 |
| Main LR progression | `1e-7 → 1e-4 → 1e-5` |
| Backbone stage learning-rate multiplier | 0.1 |
| LR decay | Factor 0.1 at epoch 60 |
| Gradient global-norm clipping | 0.1 |
| Batch size / data workers | 4 / 8 |
| Teacher implementation / decay | `SimpleModelEMA` / `0.9999` |
| EMA start epoch index | 4; initial teacher copy uses decay 0 |
| Total epochs | 100 |

`use_simple_ema: True` selects the fixed-decay teacher implementation. `ema_decay_type: exponential` in the model base does not change that implementation.

### Data augmentation

| Operation | Current setting |
| --- | --- |
| Resize | Target bound 640×640, keep aspect ratio |
| Batch padding | Multiple of 32 |
| Normalization mean / std | `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` |
| Paired horizontal flip | Probability 0.5 |
| First rotation | One of 0°, 90°, 180°, −90° |
| Additional rotation | 30° or 60° with probability 0.5 |
| Color jitter | Probability 0.8; brightness/contrast/saturation 0.4; hue 0.1 |
| Gaussian blur | Probability 0.5; sigma 0.1–2.0 |
| Grayscale | Probability 0.2 |
| Random erasing | Three passes, probabilities 0.7 / 0.5 / 0.3 |
| Paired small-box filter | Minimum edge 2 pixels after transformation |

Keeping the aspect ratio means that 640×640 is a target bound, not a guarantee that every unpadded image is square.

## Reproduction notes

The working snapshot should not be presented as an exact reconstruction of the paper's training run.

| DroneVehicle stage | Paper duration | Current duration |
| --- | ---: | ---: |
| Labeled-modality burn-in, K1 | 20 | 5 |
| Single-modality teacher–student learning, K2 | 10 | 10 |
| SM-guided dual-modality training, K3 | 15 | 20 |
| DMD refinement, K4 | 20 | 65 |
| Total | 65 | 100 |

The paper's duration tuple corresponds to the following zero-based boundaries:

```yaml
semi_start_epochs: 20
stage2_start_epochs: 30
stage3_start_epochs: 45
epoch: 65
```

This is a translation of the paper's stage lengths, not a separately validated reproduction configuration. Changing these four values alone does not resolve implementation-level differences.

<details>
<summary>Implementation details relevant to an exact reproduction</summary>

- The current trainer already calls the full label-pair processing routine during Stage 1's semi-supervised part. The paper introduces full PLA for Stage 2 and Stage 3.
- Label-bag fallback initialization is controlled by `semi_start_epochs + 4`, rather than directly by the Stage 2 boundary.
- The current `linear` unsupervised weighting can exceed 1 before returning to 1; it is not a strict 0-to-1 linear ramp.
- PLF computes statistics from teacher scores above 0.2 and uses the installed Paddle default standard-deviation behavior. Its final score mask does not enforce 0.2 as a hard lower bound.
- The SDLM search scale is currently hard-coded to 1.0 and the default shape-IoU acceptance threshold is 0.7. There is no explicit category-consistency condition in that matching loop.
- Matched VIS supervision uses the teacher's center with IR ground-truth width, height and angle.
- `psudo_label_threhold: 0.6` is a historical configuration field and is not used as the active fixed filtering threshold. Several `train_cfg` distillation fields are also not consumed by the active loss path.
- The benchmark data pipeline reads paired annotation JSONs and filters paired polygons using both geometries. This interface needs to be considered when defining a strict annotation-file-independent training pipeline.

</details>

For a comparison, record the actual configuration, initialization checkpoint, student/teacher identity, seed, training budget, data version and evaluation protocol. Keep the best and final checkpoints distinct.

## Troubleshooting

| Symptom or question | What to check |
| --- | --- |
| `ModuleNotFoundError: paddle` | Install PaddlePaddle in the same Python environment that runs the scripts. |
| `ModuleNotFoundError: ext_op` | Compile `ppdet/ext_op` in that environment. |
| CUDA / custom-operator ABI errors | Rebuild the operator against the active Python/Paddle/CUDA combination. |
| Invalid GPU ordinal | `device` is a logical visible-device index; start with `CUDA_VISIBLE_DEVICES=0` and `gpu:0`. |
| Another implementation's `ppdet` is imported | Run from the intended project and inspect `ppdet.__file__`. |
| Fewer dataset records than JSON images | Empty or invalid samples can be filtered by the reader. |
| Missing dataset files | Update every relevant dataset root and check paired filenames and image IDs. |
| Filename sorting raises an integer-conversion error | Adapt the inference sorting rule to the actual image naming convention. |
| Selecting `.pdema` still reports a missing checkpoint | Keep its companion `.pdparams` file alongside it for the current loader. |
| VIS evaluation looks wrong | Check the predicted modality as well as the GT file; changing only GT is insufficient. |
| `0.6` in YAML does not change pseudo-label counts | The active filtering path is batch-adaptive; inspect the trainer's PLF implementation. |
| Why are there no weights in the Git checkout? | Large checkpoints and experiment outputs are kept outside source control. |
