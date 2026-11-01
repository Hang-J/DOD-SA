# DOD-SA · DroneVehicle / OBB

[Paper](https://arxiv.org/abs/2508.10445) · [Repository guide](https://github.com/Hang-J/DOD-SA#readme) · [中文说明](README_zh.md)

This project contains the oriented-box implementation of DOD-SA for DroneVehicle. The primary entry points are:

| Task | File |
| --- | --- |
| Train / resume | `tools/train_DAOD_no_flip_supression.py` |
| Evaluate | `tools/eval_multi_DAOD.py` |
| Paired IR/VIS inference | `tools/multi_infer_paired_DAOD.py` |
| Main training loop and PLA | `ppdet/engine/trainer_DAOD_no_flip_supression.py` |
| Model architecture | `ppdet/modeling/architectures/damsdet_rotate.py` |

## Setup

Run from this project directory, which directly contains `configs`, `ppdet`, and `tools`.

Use a CUDA-compatible PaddlePaddle installation and run `python -m pip install -r requirements.txt`. Import, config and CLI checks were performed with Python 3.8.20 / PaddlePaddle GPU 2.5.2 / NumPy 1.23.5 / OpenCV 4.6.0.66.

Build rotated-box custom operators using [these instructions](ppdet/ext_op/README.md). Deformable-attention operator instructions are [here](ppdet/modeling/transformers/ext_op/README.md). The CLI scripts import the local project directly; editable installation is optional.

## Dataset

Edit [`configs/datasets/rbox_detection_drone-vechal_paired.yml`](configs/datasets/rbox_detection_drone-vechal_paired.yml) to set the dataset root and annotation paths. The current benchmark reader expects:

```text
rbox_Drone_Vehicle/
├── train/
│   ├── trainimg/        # VIS
│   └── trainimgr/       # IR
├── val/
│   ├── valimg/          # VIS
│   └── valimgr/         # IR
├── train_vis_segmentation_paired.json
├── train_ir_segmentation_paired.json
├── val_vis_segmentation_paired.json
├── val_ir_segmentation_paired.json
└── label_list.txt
```

Dataset and initialization-weight links are in the [repository guide](https://github.com/Hang-J/DOD-SA#data-and-initialization-weights). Pretrained ResNet / RT-DETR weights are initialization weights, not trained DOD-SA checkpoints.

## Train

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train_DAOD_no_flip_supression.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --eval
```

Optional overrides: `-o pretrain_weights=/path/to/backbone.pdparams save_dir=outputs/my_run`. Resume with `-r /path/to/checkpoint`. The default device is logical `gpu:0`; choose another visible device with `-o device=gpu:1`.

## Evaluate and infer

Use `.pdema` for the EMA teacher or `.pdparams` for the student in this implementation. Standalone evaluation loads the specified file into the evaluation model.

```bash
CUDA_VISIBLE_DEVICES=0 python tools/eval_multi_DAOD.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  -o weights=/path/to/best_model.pdema
```

This entry evaluates IR predictions against the IR annotations in `EvalDataset`. It has no VIS-output selector. To evaluate VIS, use the VIS member of paired predictions with VIS ground truth; replacing the annotation path alone does not select VIS predictions.

```bash
CUDA_VISIBLE_DEVICES=0 python tools/multi_infer_paired_DAOD.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --infer_vis_dir=/path/to/val/valimg \
  --infer_ir_dir=/path/to/val/valimgr \
  --output_dir=outputs/paired_predictions \
  -o weights=/path/to/best_model.pdema
```

Inference expects paired DroneVehicle numeric filenames. Adapt the filename sorting for another dataset.

## Configuration

| Setting | Current working configuration |
| --- | --- |
| Backbone / feature levels | ResNet-50-vd / 3 |
| Decoder layers / attention heads / queries | 6 / 8 / 300 |
| Batch size | 4 |
| AdamW learning rate / weight decay | `1e-4` / `1e-4` |
| EMA decay | `0.9999` |
| Semi-supervised / Stage 2 / Stage 3 starts, zero-based | 5 / 15 / 35 |
| Total epochs | 100 |

The manuscript's DroneVehicle schedule is `K1/K2/K3/K4 = 20/10/15/20`, i.e. boundaries 20/30/45 and 65 total epochs. The current defaults are a working snapshot; they are not asserted to be the exact paper-run configuration. This release does not change the local training algorithm or hyperparameters. Paper-reported results are listed in the [repository guide](https://github.com/Hang-J/DOD-SA#reported-results).

Older `train_DAOD.py`, generic export helpers and experimental trainers are historical entry points. Use the primary scripts listed above for this working version.
