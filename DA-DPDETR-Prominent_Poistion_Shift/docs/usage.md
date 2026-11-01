# Training, Evaluation, and Inference

[Project home](../README.md) · [中文](usage_zh.md)

## Training

All OBB commands below run from the directory containing `tools`, `configs`, and `ppdet`.

### Train with validation

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train_DAOD_no_flip_supression.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --eval \
  -o save_dir=outputs/dronevehicle
```

The model base points to a downloadable ResNet-50 pretrained weight file. To use a local file explicitly:

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train_DAOD_no_flip_supression.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --eval \
  -o pretrain_weights=/path/to/ResNet50_vd_ssld_v2_pretrained.pdparams \
     save_dir=outputs/dronevehicle
```

### GPU selection and fixed seed

`CUDA_VISIBLE_DEVICES=2` exposes physical GPU 2 as logical `gpu:0`. The primary entry defaults to logical `gpu:0`; `-o device=gpu:1` selects the second visible logical GPU when more than one is exposed.

`--enable_ce` calls the entry's seed-setting path with seed 0. It does not by itself establish bitwise deterministic behavior for every GPU operation. The staged workflow documented here is single-GPU; multi-GPU launcher support is not claimed for this trainer.

### Current stage boundaries

All configured epoch indices are zero-based:

| Epoch indices | Current operation | Duration |
| --- | --- | ---: |
| 0–4 | SM-Branch labeled-modality burn-in | 5 |
| 5–14 | SM-Branch teacher–student learning | 10 |
| 15–34 | SM-Branch guides DMD-Branch | 20 |
| 35–99 | DMD-Branch refinement | 65 |

Thus Stage 2 begins at the 16th displayed training round when counting rounds from 1. The currently committed schedule differs from the paper's schedule; see the reproduction section before using the defaults for a paper comparison.

### Resume training

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train_DAOD_no_flip_supression.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --eval \
  -r outputs/dronevehicle/damsdet_r_paired_DAOD_r50vd_6x/14 \
  -o save_dir=outputs/dronevehicle
```

Use the prefix of an existing checkpoint and keep its companion files. The staged trainer also attempts to load `vis_gt_data_<start_epoch-1>.pdparams` from the same directory. Its label-pair history is part of the training state. Exact student/teacher and optimizer continuation should be checked when moving checkpoints between historical implementations; this update did not validate resume equivalence.

## Outputs and checkpoints

With the example `save_dir`, the output structure is approximately:

```text
outputs/dronevehicle/
├── terminal.log
└── damsdet_r_paired_DAOD_r50vd_6x/
    ├── 14.pdparams
    ├── 14.pdema
    ├── 14.pdopt
    ├── best_model.pdparams
    ├── best_model.pdema
    ├── best_model.pdopt
    ├── model_final.pdparams
    ├── model_final.pdema
    ├── model_final.pdopt
    └── vis_gt_data_<epoch_id>.pdparams
```

The exact files depend on validation and the point at which training has reached.

| File | Meaning in the current primary OBB save path |
| --- | --- |
| `.pdparams` | Student model weights |
| `.pdema` | EMA teacher weights |
| `.pdopt` | Optimizer / scheduler state and saved epoch |
| `vis_gt_data_*.pdparams` | Dynamic VIS label-pair bag |
| `terminal.log` | Terminal output captured under `save_dir` |

Do not identify an initialization file, a label-bag file, and a detector checkpoint solely by their shared `.pdparams` suffix. The current pretraining loader also expects the companion `.pdparams` path to exist when a `.pdema` file is selected; keep paired checkpoint files together.

## Evaluation

### IR mAP on DroneVehicle

```bash
CUDA_VISIBLE_DEVICES=0 python tools/eval_multi_DAOD.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --classwise \
  --output_eval=outputs/eval_ir \
  -o weights=/path/to/best_model.pdema
```

This evaluates the IR prediction against the IR annotations selected by `EvalDataset`. The rotated-box evaluator defaults to IoU 0.5 and 11-point AP interpolation. `--output_eval` writes predictions, normally to `bbox.json` when no per-image output mapping is supplied.

For student evaluation, specify the corresponding `.pdparams` file. The standalone path loads the selected file into its evaluation model; `test_cfg.inference_on: teacher` alone does not select the EMA checkpoint file.

### VIS evaluation

The current standalone OBB evaluator has no VIS-output selection argument. To evaluate VIS, use the **VIS member of paired predictions** with matching VIS ground truth and the same rotated-box metric. Changing only `EvalDataset.anno_path` while continuing to output IR boxes gives a different, incorrect evaluation pairing.

The paired forward path returns `bbox_vis`, `bbox_ir`, and `bbox_num`. The two physical modality outputs must remain associated with the correct image IDs and original-image coordinate system.

### Metric conventions

| Dataset | Reported metric | Preferred direction |
| --- | --- | --- |
| DroneVehicle | Rotated mAP at IoU 0.5 | Higher |
| FLIR | mAP50, mAP75, COCO-style mAP50:95 | Higher |
| CVC-14 | Log-average miss rate MR⁻², Reasonable subsets | Lower |
| KAIST | MR⁻² over the specified illumination, scale and occlusion subsets | Lower |

Raw OBB JSON predictions and horizontal COCO pedestrian results have different box representations. Convert and validate the representation before using an evaluator from the other implementation.

## Paired-image inference

### Image directories

```bash
CUDA_VISIBLE_DEVICES=0 python tools/multi_infer_paired_DAOD.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --infer_vis_dir=/path/to/val/valimg \
  --infer_ir_dir=/path/to/val/valimgr \
  --output_dir=outputs/paired_predictions \
  --draw_threshold=0.2 \
  -o weights=/path/to/best_model.pdema
```

### One image pair

```bash
CUDA_VISIBLE_DEVICES=0 python tools/multi_infer_paired_DAOD.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --infer_vis_img=/path/to/visible/00001.jpg \
  --infer_ir_img=/path/to/infrared/00001.jpg \
  --output_dir=outputs/one_pair \
  -o weights=/path/to/best_model.pdema
```

The current OBB script sorts filenames by the DroneVehicle numeric identifier. Use paired filenames and adapt the sorting rule for a different naming convention. `draw_threshold` controls visualization, not the PLF threshold used during training.

## FLIR, CVC-14, and KAIST

These datasets use the [HBB implementation](https://github.com/Hang-J/DOD-SA/blob/main/DA-DPDETR-Prominent_Position_Shift-notheta/README.md), not the DroneVehicle rotated-box data pipeline.

### Dataset selection

The HBB [`coco_detection_kaist_paired.yml`](https://github.com/Hang-J/DOD-SA/blob/main/DA-DPDETR-Prominent_Position_Shift-notheta/configs/datasets/coco_detection_kaist_paired.yml) contains separate dataset blocks. Enable one block and update class count, image paths, training annotations, and evaluation annotations together.

| Dataset | Main expected paths |
| --- | --- |
| FLIR | `FLIR-image/{vi-train,ir-train,vi-test,ir-test}/`, `train_ir.json`, `val_ir.json` |
| CVC-14 | `train_DeformCAT/{vis,ir}/images/`, `val_DeformCAT/{vis,ir}/images/`, paired COCO JSON files |
| KAIST | `train_imgs/{vis,ir}/`, `val_imgs/{vis,ir}/`, `coco_annotations/` |

The checked-in active HBB block is CVC-14. It swaps the stream names to train with VIS labels: the training `ir_*` fields refer to physical VIS, and `vis_*` fields refer to physical IR. Verify which physical modality each output and evaluation annotation represents.

From the HBB project directory, the primary training entry has the same name:

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train_DAOD_no_flip_supression.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --eval
```

The single shared HBB configuration is not a set of separate, exact paper recipes for all three datasets. Dataset selection, stage schedule and evaluation protocol need to be set for the intended experiment.

### Pedestrian MR evaluation

Use the [pedestrian evaluation scripts](https://github.com/Hang-J/DOD-SA/blob/main/evaluation_script/evaluation_script.py) from the full GitHub repository. Run the following commands from the **repository root**, rather than either implementation directory:

```bash
python evaluation_script/eval_cvc14.py \
  --gt evaluation_script/CVC-14_val_ir_coco_paired.json \
  --result /path/to/ir_bbox.json
```

The CVC-14 evaluator supports `--day-list`, `--night-list`, `--min-height`, and explicit image-size arguments; consult `--help` when matching another result format.

```bash
python evaluation_script/evaluation_script.py \
  --annFile evaluation_script/KAIST_annotation_Liu.json \
  --rstFiles /path/to/kaist_bbox.json
```

Match the physical modality, image IDs, result scale, ignored boxes and subset protocol. The detector's default COCO AP output does not replace the MR⁻² metric reported in the pedestrian tables.
