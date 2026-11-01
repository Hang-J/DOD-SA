# DOD-SA

## Infrared-Visible Decoupled Object Detection with Single-Modality Annotations

**Hang Jin, Chenqiang Gao, Junjie Guo, Fangcen Liu, Qinyao Chang, Kanghui Tian, and Deyu Meng**

[Paper](https://arxiv.org/abs/2508.10445) · [PDF](https://arxiv.org/pdf/2508.10445) · [中文完整文档](README_zh.md) · [GitHub](https://github.com/Hang-J/DOD-SA)

DOD-SA addresses infrared–visible object detection when training annotations are available for a single modality. It learns to predict the infrared and visible positions of each object separately, accounting for spatial displacement between the two images.

The framework combines a **Single- and Dual-Modality Collaborative Teacher-Student Network (CoSD-TSNet)**, a **Progressive and Self-Tuning Training Strategy (PaST)**, and a **Pseudo Label Assigner (PLA)**. The implementation builds on PaddleDetection, RT-DETR, and DPDETR.

![DOD-SA framework](https://github.com/user-attachments/assets/d8b1e71d-4468-4b9e-b46c-56180035408c)

## Contents

- [Method overview](#method-overview)
- [Implementations and code map](#implementations-and-code-map)
- [Environment and installation](#environment-and-installation)
- [Data preparation](#data-preparation)
- [Configuration reference](#configuration-reference)
- [Training](#training)
- [Outputs and checkpoints](#outputs-and-checkpoints)
- [Evaluation](#evaluation)
- [Paired-image inference](#paired-image-inference)
- [FLIR, CVC-14, and KAIST](#flir-cvc-14-and-kaist)
- [Paper-reported results](#paper-reported-results)
- [Reproduction notes](#reproduction-notes)
- [Troubleshooting](#troubleshooting)
- [Citation and acknowledgements](#citation-and-acknowledgements)

## Method overview

### Problem setting

Each sample contains an IR image and a VIS image. In the IR-annotated setting, the intended training supervision consists of IR ground truth and mined VIS pseudo-labels. At inference, the dual-modality decoupled branch outputs an object category and separate IR/VIS boxes.

The two predicted boxes can have different centers. This is useful when object motion, acquisition time, or camera geometry causes a target to occupy different locations in the image pair. The VIS-annotated setting reverses the labeled and unlabeled modality roles.

### Collaborative teacher–student network

| Component | Role | Implementation |
| --- | --- | --- |
| IR / VIS streams | Extract modality-specific multi-scale features | Two ResNet backbones and two HybridEncoders |
| SM-Branch | Learn single-modality detection and generate initial pseudo-labels | `transformer_single` and `detr_head_single` |
| DMD-Branch | Fuse both streams and regress separate modality positions | `transformer_DPDETR` and `detr_head_DPDETR` |
| EMA teacher | Supply progressively updated pseudo-labels | `SimpleModelEMA` |

The primary architecture is [`DAMSDET_Rotate_Paired_DAOD`](DA-DPDETR-Prominent_Poistion_Shift/ppdet/modeling/architectures/damsdet_rotate.py). Inference through `infer_paired` executes the DMD-Branch. The model object still contains its training modules; take this into account when counting parameters.

### Progressive training

The paper describes three stages:

```mermaid
flowchart LR
    A["Stage 1: SM-Branch training"] --> B["Stage 2: SM-Branch guides DMD-Branch"]
    B --> C["Stage 3: DMD-Branch refinement"]
    C --> D["Inference: separate IR and VIS boxes"]
```

Stage 1 includes labeled-modality burn-in followed by single-modality teacher–student learning. Stage 2 introduces the dual-modality decoupled detector while retaining single-modality supervision. Stage 3 uses the dual-modality teacher to refine the dual-modality student.

The working implementation and the paper's exact scheduling details should be distinguished; see [reproduction notes](#reproduction-notes).

### Pseudo-label assignment

PLA contains three components:

1. **PLF:** select teacher detections using a batch-adaptive confidence threshold.
2. **SDLM:** search around each labeled-modality box and match a candidate using shape similarity.
3. **DLC:** maintain label-pair history so supervision can persist when a current pseudo-label is missing.

The current OBB matcher aligns candidate centers for IoU comparison, uses a local search region and greedy one-to-one assignment, and stores the label-pair bag in `vis_gt_data`. See [`paired_label_processing()`](DA-DPDETR-Prominent_Poistion_Shift/ppdet/engine/trainer_DAOD_no_flip_supression.py) for the implementation.

## Implementations and code map

| Implementation | Dataset | Box representation | Guide |
| --- | --- | --- | --- |
| OBB | DroneVehicle | Oriented boxes / polygons | This document |
| HBB | FLIR, CVC-14, KAIST | Horizontal boxes | [HBB guide](DA-DPDETR-Prominent_Position_Shift-notheta/README.md) |

The GitHub repository retains the directory names `DA-DPDETR-Prominent_Poistion_Shift` and `DA-DPDETR-Prominent_Position_Shift-notheta`. Each is an independent Python project; neither has an additional nested `DA-DPDETR/` directory.

```text
DOD-SA/
├── README.md
├── README_zh.md
├── DA-DPDETR-Prominent_Poistion_Shift/
│   ├── configs/
│   ├── ppdet/
│   ├── tools/
│   └── requirements.txt
├── DA-DPDETR-Prominent_Position_Shift-notheta/
│   ├── configs/
│   ├── ppdet/
│   ├── tools/
│   └── requirements.txt
└── evaluation_script/
```

Key OBB files:

| File | Purpose |
| --- | --- |
| [`tools/train_DAOD_no_flip_supression.py`](DA-DPDETR-Prominent_Poistion_Shift/tools/train_DAOD_no_flip_supression.py) | Primary train / resume entry |
| [`tools/eval_multi_DAOD.py`](DA-DPDETR-Prominent_Poistion_Shift/tools/eval_multi_DAOD.py) | Standalone IR evaluation |
| [`tools/multi_infer_paired_DAOD.py`](DA-DPDETR-Prominent_Poistion_Shift/tools/multi_infer_paired_DAOD.py) | Paired-image visualization |
| [`ppdet/engine/trainer_DAOD_no_flip_supression.py`](DA-DPDETR-Prominent_Poistion_Shift/ppdet/engine/trainer_DAOD_no_flip_supression.py) | Stage switching, teacher predictions, PLA and optimization |
| [`ppdet/modeling/architectures/damsdet_rotate.py`](DA-DPDETR-Prominent_Poistion_Shift/ppdet/modeling/architectures/damsdet_rotate.py) | Single- and dual-modality forward paths |
| [`ppdet/modeling/transformers/dpdetr_transformer.py`](DA-DPDETR-Prominent_Poistion_Shift/ppdet/modeling/transformers/dpdetr_transformer.py) | Single / decoupled dual-modality decoders |
| [`ppdet/modeling/losses/detr_loss.py`](DA-DPDETR-Prominent_Poistion_Shift/ppdet/modeling/losses/detr_loss.py) | Classification, box and angle losses |
| [`ppdet/optimizer/ema.py`](DA-DPDETR-Prominent_Poistion_Shift/ppdet/optimizer/ema.py) | Teacher weight averaging |

Use the primary entries above. Generic training/export helpers and old experimental trainers are historical files; they are not interchangeable with the current staged trainer.

## Environment and installation

### Environment checked for this update

| Component | Version |
| --- | --- |
| Python | 3.8.20 |
| PaddlePaddle GPU | 2.5.2 |
| NumPy | 1.23.5 |
| OpenCV | 4.6.0.66 |

These versions were used for import, configuration and CLI checks. A complete training run, a fresh CUDA extension build, and checkpoint-resume equivalence were not revalidated by this documentation update.

### Install dependencies

```bash
git clone https://github.com/Hang-J/DOD-SA.git
cd DOD-SA/DA-DPDETR-Prominent_Poistion_Shift
```

If using a standalone local copy, open the directory that directly contains `configs`, `ppdet`, and `tools` instead.

Install a [PaddlePaddle build compatible with your CUDA environment](https://www.paddlepaddle.org.cn/install/quick), then install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

The dependency file is [`requirements.txt`](DA-DPDETR-Prominent_Poistion_Shift/requirements.txt). The scripts insert the local project into `sys.path`; editable package installation is not required for the commands in this guide.

### Build custom operators

Build the rotated-box operators in the active Python environment:

```bash
cd ppdet/ext_op
python setup.py install
cd ../..
```

Details: [rotated-box operator instructions](DA-DPDETR-Prominent_Poistion_Shift/ppdet/ext_op/README.md).

Source for the optional custom multi-scale deformable-attention operator is also included:

```bash
cd ppdet/modeling/transformers/ext_op
python setup_ms_deformable_attn_op.py install
cd ../../../..
```

See [deformable-attention instructions](DA-DPDETR-Prominent_Poistion_Shift/ppdet/modeling/transformers/ext_op/README.md) for operator checks. Compile against your own environment rather than copying another machine's `build/` or `.so` files.

### Check the installation

```bash
python -c "import paddle, ppdet; print(paddle.__version__); print(ppdet.__file__)"
python tools/train_DAOD_no_flip_supression.py --help
python tools/eval_multi_DAOD.py --help
python tools/multi_infer_paired_DAOD.py --help
```

The printed `ppdet` path should belong to the implementation you selected.

## Data preparation

### Downloads

These are the dataset and initialization-weight links already provided by the project:

| Dataset | Download | Training label modality in the reported experiment |
| --- | --- | --- |
| DroneVehicle | [Google Drive](https://drive.google.com/file/d/1GLwW93BTqaaB_IJ96X_3oNO0RJgfqdR-/view?usp=drive_link) | IR or VIS |
| FLIR | [Google Drive](https://drive.google.com/file/d/1oZM_92-AYNflklvFlTUJUqUAAzBPX96f/view?usp=drive_link) | IR |
| CVC-14 | [Google Drive](https://drive.google.com/file/d/1Lcfm-baMqW2A3pYgCogBgWv0eXwnXUaJ/view?usp=drive_link) | VIS |
| KAIST | [Google Drive](https://drive.google.com/file/d/1vI82_bOGS82vvtn9zroNs6v7yGfg18nY/view?usp=drive_link) | IR |

Initialization weights: [ResNet-50](https://drive.google.com/file/d/1fvGWHRctR8q1LOrjQppp564xCmUw9qjz/view?usp=drive_link) · [RT-DETR](https://drive.google.com/file/d/1_evLYQ8OSCDbBOTDcalUNzVRixSAVEZ1/view?usp=drive_link).

Initialization weights do not contain a fully trained DOD-SA detector. Large checkpoints and datasets are excluded from Git tracking.

### DroneVehicle directory layout

```text
rbox_Drone_Vehicle/
├── train/
│   ├── trainimg/                       # VIS images
│   └── trainimgr/                      # IR images
├── val/
│   ├── valimg/                         # VIS images
│   └── valimgr/                        # IR images
├── train_vis_segmentation_paired.json
├── train_ir_segmentation_paired.json
├── val_vis_segmentation_paired.json
├── val_ir_segmentation_paired.json
└── label_list.txt
```

Configure [`configs/datasets/rbox_detection_drone-vechal_paired.yml`](DA-DPDETR-Prominent_Poistion_Shift/configs/datasets/rbox_detection_drone-vechal_paired.yml). Update `dataset_dir` in **TrainDataset, EvalDataset, EvalDataset2, and TestDataset**, as applicable, and verify the filenames against the downloaded files. The checked-in absolute dataset paths are examples from the development environment.

The paper's processed split contains 17,990 training pairs and 1,469 test pairs. The default reader filters empty samples, so the number of loaded records can be smaller than the JSON image count.

### Annotation format

The OBB reader uses COCO-style JSON with quadrilateral polygons. A minimal illustrative annotation is:

```json
{
  "images": [{"id": 1, "file_name": "00001.jpg", "width": 840, "height": 712}],
  "categories": [{"id": 1, "name": "car"}],
  "annotations": [{
    "id": 1,
    "image_id": 1,
    "category_id": 1,
    "bbox": [100, 100, 40, 20],
    "area": 800,
    "iscrowd": 0,
    "segmentation": [[100, 100, 140, 100, 140, 120, 100, 120]]
  }]
}
```

`bbox` is COCO `[x, y, width, height]`; `segmentation` stores the oriented quadrilateral. The example shows one category only; the real DroneVehicle configuration uses five. Preserve the provided category IDs and paired object ordering across the IR/VIS JSON files. Internal rotated-box angles are in radians and follow the code's OpenCV-style conversion.

The current benchmark loader expects both modality JSON files and paired polygons. Its preprocessing includes paired geometry checks. The conceptual single-modality annotation setting and this benchmark file interface should not be conflated; deleting the VIS JSON is not currently a supported way to run IR-only supervision.

### Modality roles

In the default OBB configuration, `ir_*` is the labeled physical IR stream and `vis_*` is the physical VIS stream. A VIS-supervised experiment requires consistently swapping image directories and annotation roles in all relevant dataset blocks. Changing only the evaluation annotation path does not change which model output is produced.

## Configuration reference

### Configuration files

| Configuration | Controls |
| --- | --- |
| [Main configuration](DA-DPDETR-Prominent_Poistion_Shift/configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml) | Stage boundaries, EMA and supervision settings |
| [Model configuration](DA-DPDETR-Prominent_Poistion_Shift/configs/DA-DPDETR/_base_/damsdet_r_paired_DAOD_r50vd.yml) | Backbone, encoder, decoders, losses and matching |
| [Optimizer configuration](DA-DPDETR-Prominent_Poistion_Shift/configs/DA-DPDETR/_base_/optimizer_6x.yml) | Epochs, learning rate, warm-up and AdamW |
| [Reader configuration](DA-DPDETR-Prominent_Poistion_Shift/configs/DA-DPDETR/_base_/rtdetr_r_DAOD_reader.yml) | Image preprocessing, augmentation and batches |
| [Dataset configuration](DA-DPDETR-Prominent_Poistion_Shift/configs/datasets/rbox_detection_drone-vechal_paired.yml) | Image directories, JSON files and classes |
| [Runtime configuration](DA-DPDETR-Prominent_Poistion_Shift/configs/runtime.yml) | Output directory, logging and snapshot frequency |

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

These datasets use the [HBB implementation](DA-DPDETR-Prominent_Position_Shift-notheta/README.md), not the DroneVehicle rotated-box data pipeline.

### Dataset selection

The HBB [`coco_detection_kaist_paired.yml`](DA-DPDETR-Prominent_Position_Shift-notheta/configs/datasets/coco_detection_kaist_paired.yml) contains separate dataset blocks. Enable one block and update class count, image paths, training annotations, and evaluation annotations together.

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

Use the [pedestrian evaluation scripts](evaluation_script/evaluation_script.py) from the full GitHub repository. Run the following commands from the **repository root**, rather than either implementation directory:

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

## Paper-reported results

These are the paper's reported values, not newly measured results from the documentation or source synchronization. Values are percentages.

| Dataset | Training labels | Metric | IR | VIS |
| --- | --- | --- | ---: | ---: |
| DroneVehicle | IR | mAP50 ↑ | 80.41 | 78.87 |
| DroneVehicle | VIS | mAP50 ↑ | 77.96 | 78.19 |
| FLIR | IR | mAP50 ↑ | 85.2 | — |
| FLIR | IR | mAP75 ↑ | 44.5 | — |
| FLIR | IR | mAP50:95 ↑ | 46.8 | — |
| CVC-14 | VIS | MR⁻² ↓ | 23.1 | 12.3 |
| KAIST | IR | MR⁻² ↓ | 23.92 | — |

[Additional comparison results](https://drive.google.com/file/d/1R-X_KsVxttoID0Q0HnCcBpNNUwb8-tDi/view?usp=drive_link)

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

## Citation and acknowledgements

```bibtex
@misc{jin2025dodsa,
  title         = {DOD-SA: Infrared-Visible Decoupled Object Detection with Single-Modality Annotations},
  author        = {Jin, Hang and Gao, Chenqiang and Guo, Junjie and Liu, Fangcen and Chang, Qinyao and Tian, Kanghui and Meng, Deyu},
  year          = {2025},
  eprint        = {2508.10445},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2508.10445},
  url           = {https://arxiv.org/abs/2508.10445}
}
```

We acknowledge [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection), [DPDETR](https://github.com/gjj45/DPDETR), [RT-DETR](https://github.com/lyuwenyu/RT-DETR), and [DINO](https://github.com/IDEA-Research/DINO). Source files retain their upstream attribution and license notices.
