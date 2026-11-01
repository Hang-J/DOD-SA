<div align="center">

# DOD-SA

### Infrared-Visible Decoupled Object Detection<br>with Single-Modality Annotations

Hang Jin, Chenqiang Gao, Junjie Guo, Fangcen Liu,<br>Qinyao Chang, Kanghui Tian, and Deyu Meng

[![arXiv](https://img.shields.io/badge/arXiv-2508.10445-b31b1b.svg)](https://arxiv.org/abs/2508.10445)
[![PaddlePaddle](https://img.shields.io/badge/Framework-PaddlePaddle-0052CC.svg)](https://www.paddlepaddle.org.cn/)
[![中文文档](https://img.shields.io/badge/README-中文-blue.svg)](README_zh.md)

[**Paper**](https://arxiv.org/abs/2508.10445) · [**PDF**](https://arxiv.org/pdf/2508.10445) · [**Results**](#main-results) · [**Getting Started**](#getting-started) · [**Citation**](#citation)

</div>

**One annotated modality. Two modality-specific predictions.**

Official implementation of **DOD-SA**, a framework for infrared–visible object detection with single-modality annotations. Given paired images, DOD-SA predicts a separate bounding box for each modality, learning to localize objects despite spatial displacement between infrared and visible images.

<p align="center">
  <img src="DA-DPDETR-Prominent_Poistion_Shift/assets/framework.jpg" alt="DOD-SA framework: collaborative teacher–student network, progressive training, and pseudo-label assignment" width="100%">
</p>

## Overview

DOD-SA connects single-modality supervision to dual-modality decoupled detection through three components:

- **CoSD-TSNet — collaborative teacher–student learning.** Single- and dual-modality branches work together to learn from the annotated modality and generate supervision for its counterpart.
- **PaST — progressive and self-tuning training.** Training progresses from single-modality learning to guided dual-modality learning and dual-modality refinement.
- **PLA — pseudo-label assignment.** Pseudo-label filtering, shape-aware matching, and dynamic correction establish and update correspondences across modalities.

The repository includes oriented-box detection on **DroneVehicle** and horizontal-box detection on **FLIR, CVC-14, and KAIST**. See the [method guide](DA-DPDETR-Prominent_Poistion_Shift/docs/method.md) for the architecture and code map.

## Main Results

| Dataset | Annotated modality | Metric | Infrared | Visible |
| :--- | :---: | :--- | ---: | ---: |
| DroneVehicle | IR | mAP50 ↑ | **80.41** | **78.87** |
| DroneVehicle | VIS | mAP50 ↑ | **77.96** | **78.19** |
| FLIR | IR | mAP50 ↑ | **85.2** | — |
| FLIR | IR | mAP75 ↑ | **44.5** | — |
| FLIR | IR | mAP50:95 ↑ | **46.8** | — |
| CVC-14 | VIS | MR⁻² ↓ | **23.1** | **12.3** |
| KAIST | IR | MR⁻² ↓ | **23.92** | — |

All values are percentages reported in the paper. ↑ higher is better; ↓ lower is better. MR results follow the paper's Reasonable-subset protocols.

[Additional comparison results](https://drive.google.com/file/d/1R-X_KsVxttoID0Q0HnCcBpNNUwb8-tDi/view?usp=drive_link)

## Getting Started

### Installation

Install [PaddlePaddle with GPU support](https://www.paddlepaddle.org.cn/install/quick) for your CUDA environment, then:

```bash
git clone https://github.com/Hang-J/DOD-SA.git
cd DOD-SA/DA-DPDETR-Prominent_Poistion_Shift
python -m pip install -r requirements.txt

# Build the rotated-box operators for DroneVehicle.
cd ppdet/ext_op
python setup.py install
cd ../..
```

See the [installation guide](DA-DPDETR-Prominent_Poistion_Shift/docs/installation.md) for the reference environment and custom-operator instructions.

### Datasets and Initialization Weights

| Dataset | Detection task | Implementation | Download |
| :--- | :--- | :---: | :---: |
| DroneVehicle | Oriented vehicle detection | [OBB](DA-DPDETR-Prominent_Poistion_Shift) | [Google Drive](https://drive.google.com/file/d/1GLwW93BTqaaB_IJ96X_3oNO0RJgfqdR-/view?usp=drive_link) |
| FLIR | Horizontal object detection | [HBB](DA-DPDETR-Prominent_Position_Shift-notheta) | [Google Drive](https://drive.google.com/file/d/1oZM_92-AYNflklvFlTUJUqUAAzBPX96f/view?usp=drive_link) |
| CVC-14 | Pedestrian detection | [HBB](DA-DPDETR-Prominent_Position_Shift-notheta) | [Google Drive](https://drive.google.com/file/d/1Lcfm-baMqW2A3pYgCogBgWv0eXwnXUaJ/view?usp=drive_link) |
| KAIST | Pedestrian detection | [HBB](DA-DPDETR-Prominent_Position_Shift-notheta) | [Google Drive](https://drive.google.com/file/d/1vI82_bOGS82vvtn9zroNs6v7yGfg18nY/view?usp=drive_link) |

Initialization weights: [ResNet-50](https://drive.google.com/file/d/1fvGWHRctR8q1LOrjQppp564xCmUw9qjz/view?usp=drive_link) · [RT-DETR](https://drive.google.com/file/d/1_evLYQ8OSCDbBOTDcalUNzVRixSAVEZ1/view?usp=drive_link).

For DroneVehicle, download the paired images and annotations, then update the dataset paths in [`rbox_detection_drone-vechal_paired.yml`](DA-DPDETR-Prominent_Poistion_Shift/configs/datasets/rbox_detection_drone-vechal_paired.yml). The [data preparation guide](DA-DPDETR-Prominent_Poistion_Shift/docs/data_preparation.md) describes the directory layout and annotation format.

### Training

Run the following from the OBB implementation directory:

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train_DAOD_no_flip_supression.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --eval
```

### Evaluation and Inference

Evaluate an infrared checkpoint on DroneVehicle:

```bash
CUDA_VISIBLE_DEVICES=0 python tools/eval_multi_DAOD.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  -o weights=/path/to/best_model.pdema
```

Visualize detections for paired infrared and visible images:

```bash
CUDA_VISIBLE_DEVICES=0 python tools/multi_infer_paired_DAOD.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --infer_vis_dir=/path/to/visible \
  --infer_ir_dir=/path/to/infrared \
  --output_dir=outputs/predictions \
  -o weights=/path/to/best_model.pdema
```

The [usage guide](DA-DPDETR-Prominent_Poistion_Shift/docs/usage.md) covers checkpoints, resume, VIS evaluation, and FLIR/CVC-14/KAIST evaluation.

## Documentation

| Guide | Contents |
| :--- | :--- |
| [Method and code structure](DA-DPDETR-Prominent_Poistion_Shift/docs/method.md) | Network, training stages, pseudo-label assignment, implementation map |
| [Installation](DA-DPDETR-Prominent_Poistion_Shift/docs/installation.md) | Environment, dependencies, custom operators |
| [Data preparation](DA-DPDETR-Prominent_Poistion_Shift/docs/data_preparation.md) | Downloads, directory layout, annotations, modality roles |
| [Training and evaluation](DA-DPDETR-Prominent_Poistion_Shift/docs/usage.md) | Training, checkpoints, evaluation, paired-image inference |
| [Technical reference](DA-DPDETR-Prominent_Poistion_Shift/docs/technical_reference.md) | Configuration, reproduction notes, troubleshooting |

For questions and bug reports, please open an [issue](https://github.com/Hang-J/DOD-SA/issues).

## Citation

If you find DOD-SA useful in your research, please cite:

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

## Acknowledgements

This project builds on [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection), [DPDETR](https://github.com/gjj45/DPDETR), [RT-DETR](https://github.com/lyuwenyu/RT-DETR), and [DINO](https://github.com/IDEA-Research/DINO). We thank their authors for sharing their work.
