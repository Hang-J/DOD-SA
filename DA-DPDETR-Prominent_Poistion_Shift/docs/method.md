# Method and Code Structure

[Project home](../README.md) · [中文](method_zh.md)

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

The primary architecture is [`DAMSDET_Rotate_Paired_DAOD`](../ppdet/modeling/architectures/damsdet_rotate.py). Inference through `infer_paired` executes the DMD-Branch. The model object still contains its training modules; take this into account when counting parameters.

### Progressive training

The paper describes three stages:

```mermaid
flowchart LR
    A["Stage 1: SM-Branch training"] --> B["Stage 2: SM-Branch guides DMD-Branch"]
    B --> C["Stage 3: DMD-Branch refinement"]
    C --> D["Inference: separate IR and VIS boxes"]
```

Stage 1 includes labeled-modality burn-in followed by single-modality teacher–student learning. Stage 2 introduces the dual-modality decoupled detector while retaining single-modality supervision. Stage 3 uses the dual-modality teacher to refine the dual-modality student.

The working implementation and the paper's exact scheduling details should be distinguished; see [reproduction notes](technical_reference.md#reproduction-notes).

### Pseudo-label assignment

PLA contains three components:

1. **PLF:** select teacher detections using a batch-adaptive confidence threshold.
2. **SDLM:** search around each labeled-modality box and match a candidate using shape similarity.
3. **DLC:** maintain label-pair history so supervision can persist when a current pseudo-label is missing.

The current OBB matcher aligns candidate centers for IoU comparison, uses a local search region and greedy one-to-one assignment, and stores the label-pair bag in `vis_gt_data`. See [`paired_label_processing()`](../ppdet/engine/trainer_DAOD_no_flip_supression.py) for the implementation.

## Implementations and code map

| Implementation | Dataset | Box representation | Guide |
| --- | --- | --- | --- |
| OBB | DroneVehicle | Oriented boxes / polygons | This document |
| HBB | FLIR, CVC-14, KAIST | Horizontal boxes | [HBB guide](https://github.com/Hang-J/DOD-SA/blob/main/DA-DPDETR-Prominent_Position_Shift-notheta/README.md) |

The GitHub repository retains the directory names `DA-DPDETR-Prominent_Poistion_Shift` and `DA-DPDETR-Prominent_Position_Shift-notheta`. Each is an independent Python project; neither has an additional nested `DA-DPDETR/` directory.

```text
.
├── README.md
├── README_zh.md
├── configs/
│   ├── DA-DPDETR/
│   │   ├── damsdet_r_paired_DAOD_r50vd_6x.yml
│   │   └── _base_/
│   ├── datasets/
│   └── runtime.yml
├── ppdet/
│   ├── data/
│   ├── engine/
│   ├── modeling/
│   ├── optimizer/
│   └── metrics/
├── tools/
└── requirements.txt
```

Key OBB files:

| File | Purpose |
| --- | --- |
| [`tools/train_DAOD_no_flip_supression.py`](../tools/train_DAOD_no_flip_supression.py) | Primary train / resume entry |
| [`tools/eval_multi_DAOD.py`](../tools/eval_multi_DAOD.py) | Standalone IR evaluation |
| [`tools/multi_infer_paired_DAOD.py`](../tools/multi_infer_paired_DAOD.py) | Paired-image visualization |
| [`ppdet/engine/trainer_DAOD_no_flip_supression.py`](../ppdet/engine/trainer_DAOD_no_flip_supression.py) | Stage switching, teacher predictions, PLA and optimization |
| [`ppdet/modeling/architectures/damsdet_rotate.py`](../ppdet/modeling/architectures/damsdet_rotate.py) | Single- and dual-modality forward paths |
| [`ppdet/modeling/transformers/dpdetr_transformer.py`](../ppdet/modeling/transformers/dpdetr_transformer.py) | Single / decoupled dual-modality decoders |
| [`ppdet/modeling/losses/detr_loss.py`](../ppdet/modeling/losses/detr_loss.py) | Classification, box and angle losses |
| [`ppdet/optimizer/ema.py`](../ppdet/optimizer/ema.py) | Teacher weight averaging |

Use the primary entries above. Generic training/export helpers and old experimental trainers are historical files; they are not interchangeable with the current staged trainer.
