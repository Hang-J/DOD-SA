# DOD-SA

**Infrared-Visible Decoupled Object Detection with Single-Modality Annotations**

[Paper](https://arxiv.org/abs/2508.10445) · [中文说明](README_zh.md)

DOD-SA learns to predict separate infrared and visible bounding boxes with annotations from a single training modality. The implementation builds on PaddleDetection and DPDETR, combining a collaborative single-/dual-modality teacher–student network, progressive training (PaST), and a pseudo-label assigner (PLA).

![DOD-SA overview](https://github.com/user-attachments/assets/d8b1e71d-4468-4b9e-b46c-56180035408c)

## Choose the implementation

The two directories are independent Python projects. Run commands from the selected directory; each contains its own `ppdet`, `configs`, and `tools`.

| Directory | Bounding boxes | Datasets | Guide |
| --- | --- | --- | --- |
| [`DA-DPDETR-Prominent_Poistion_Shift`](DA-DPDETR-Prominent_Poistion_Shift) | Oriented / rotated (OBB) | DroneVehicle | [Quick start](DA-DPDETR-Prominent_Poistion_Shift/README.md) |
| [`DA-DPDETR-Prominent_Position_Shift-notheta`](DA-DPDETR-Prominent_Position_Shift-notheta) | Horizontal (HBB) | FLIR, CVC-14, KAIST | [Quick start](DA-DPDETR-Prominent_Position_Shift-notheta/README.md) |
| [`evaluation_script`](evaluation_script) | Pedestrian evaluation | CVC-14, KAIST | [Evaluation](#evaluation) |

The spelling of the existing directory names is retained for compatibility. There is no additional `DA-DPDETR/` directory beneath either project.

## Environment

Import, configuration-loading, and primary CLI checks were validated with **Python 3.8.20, PaddlePaddle GPU 2.5.2, NumPy 1.23.5, and OpenCV 4.6.0.66**. These checks do not constitute a complete training reproduction.

```bash
git clone https://github.com/Hang-J/DOD-SA.git
cd DOD-SA/DA-DPDETR-Prominent_Poistion_Shift
```

Install a [PaddlePaddle build compatible with your CUDA environment](https://www.paddlepaddle.org.cn/install/quick), then install the selected project's dependencies:

```bash
python -m pip install -r requirements.txt
```

For rotated-box training, compile the [rotated-box operators](DA-DPDETR-Prominent_Poistion_Shift/ppdet/ext_op/README.md). Source and instructions for the [deformable-attention operator](DA-DPDETR-Prominent_Poistion_Shift/ppdet/modeling/transformers/ext_op/README.md) are also included. Rebuild custom operators for your own Python, PaddlePaddle, and CUDA environment.

The command-line scripts add their own project directory to the Python import path, so an editable package installation is not required for these commands.

## Data and initialization weights

Existing benchmark downloads:

| Dataset | Download | Dataset configuration |
| --- | --- | --- |
| DroneVehicle | [Google Drive](https://drive.google.com/file/d/1GLwW93BTqaaB_IJ96X_3oNO0RJgfqdR-/view?usp=drive_link) | [OBB configuration](DA-DPDETR-Prominent_Poistion_Shift/configs/datasets/rbox_detection_drone-vechal_paired.yml) |
| FLIR | [Google Drive](https://drive.google.com/file/d/1oZM_92-AYNflklvFlTUJUqUAAzBPX96f/view?usp=drive_link) | [HBB dataset blocks](DA-DPDETR-Prominent_Position_Shift-notheta/configs/datasets/coco_detection_kaist_paired.yml) |
| CVC-14 | [Google Drive](https://drive.google.com/file/d/1Lcfm-baMqW2A3pYgCogBgWv0eXwnXUaJ/view?usp=drive_link) | [HBB dataset blocks](DA-DPDETR-Prominent_Position_Shift-notheta/configs/datasets/coco_detection_kaist_paired.yml) |
| KAIST | [Google Drive](https://drive.google.com/file/d/1vI82_bOGS82vvtn9zroNs6v7yGfg18nY/view?usp=drive_link) | [HBB dataset blocks](DA-DPDETR-Prominent_Position_Shift-notheta/configs/datasets/coco_detection_kaist_paired.yml) |

Set `dataset_dir`, image directories, and annotation filenames to match your local data. The current benchmark readers expect paired annotation JSON inputs; the guides describe the required file layouts. For HBB, enable only the dataset block you intend to use. The default active block is CVC-14 and swaps the stream names to train with VIS labels.

Initialization weights: [ResNet-50](https://drive.google.com/file/d/1fvGWHRctR8q1LOrjQppp564xCmUw9qjz/view?usp=drive_link) · [RT-DETR](https://drive.google.com/file/d/1_evLYQ8OSCDbBOTDcalUNzVRixSAVEZ1/view?usp=drive_link). These are initialization weights, not complete trained DOD-SA checkpoints.

## Train: DroneVehicle

Run inside `DA-DPDETR-Prominent_Poistion_Shift` after configuring the dataset:

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train_DAOD_no_flip_supression.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --eval
```

To use a local backbone weight file, add `-o pretrain_weights=/path/to/ResNet50_vd_ssld_v2_pretrained.pdparams`. Resume a run with `-r /path/to/checkpoint`.

The primary entry points default to logical `gpu:0`, respecting `CUDA_VISIBLE_DEVICES`; `-o device=gpu:1` selects another visible logical device. The current trainer is intended for the single-GPU staged workflow described here.

## Evaluate and infer: DroneVehicle

The current OBB checkpointer saves student weights as `.pdparams` and EMA teacher weights as `.pdema`. Choose the checkpoint explicitly; `test_cfg.inference_on` alone does not select teacher weights in standalone evaluation.

```bash
CUDA_VISIBLE_DEVICES=0 python tools/eval_multi_DAOD.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  -o weights=/path/to/best_model.pdema
```

This command evaluates the IR output against `EvalDataset`'s IR annotations. The current standalone evaluator has no VIS-output selector. VIS evaluation must use the VIS member of paired predictions together with VIS ground truth; changing the annotation file alone does not switch the predicted output.

For paired-image visualization:

```bash
CUDA_VISIBLE_DEVICES=0 python tools/multi_infer_paired_DAOD.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --infer_vis_dir=/path/to/val/valimg \
  --infer_ir_dir=/path/to/val/valimgr \
  --output_dir=outputs/paired_predictions \
  -o weights=/path/to/best_model.pdema
```

The OBB inference script sorts filenames by the numeric DroneVehicle identifier. Adapt that sorting rule before using a different naming convention.

## FLIR, CVC-14, and KAIST

Use the [HBB guide](DA-DPDETR-Prominent_Position_Shift-notheta/README.md). The supported primary script names are the same as above, run from the HBB project directory. Its dataset configuration contains separate dataset blocks and modality-swapped settings; check the selected training label and evaluation annotation together.

## Evaluation

The HBB detector's COCO evaluation reports AP metrics. The pedestrian results below use **log-average miss rate (MR⁻²)** and require the pedestrian evaluation scripts rather than the default COCO AP output.

From the repository root:

```bash
python evaluation_script/eval_cvc14.py --help
python evaluation_script/evaluation_script.py --help
```

For example, CVC-14 predictions in COCO result format can be evaluated with:

```bash
python evaluation_script/eval_cvc14.py \
  --gt evaluation_script/CVC-14_val_ir_coco_paired.json \
  --result /path/to/ir_bbox.json
```

For KAIST, select the ground truth and result files using `--annFile` and `--rstFiles`. Match the modality, image IDs, image scale, and subset protocol before comparing results.

## Reported results

These are paper-reported results, not new measurements from this repository update. AP and MR are percentages; ↑ means higher is better and ↓ means lower is better.

| Dataset | Training labels | Metric | IR | VIS |
| --- | --- | --- | ---: | ---: |
| DroneVehicle | IR | mAP₅₀ ↑ | 80.41 | 78.87 |
| DroneVehicle | VIS | mAP₅₀ ↑ | 77.96 | 78.19 |
| FLIR | IR | mAP₅₀ ↑ | 85.2 | — |
| FLIR | IR | mAP₇₅ ↑ | 44.5 | — |
| FLIR | IR | mAP₅₀:₉₅ ↑ | 46.8 | — |
| CVC-14 | VIS | MR⁻² ↓ | 23.1 | 12.3 |
| KAIST | IR | MR⁻² ↓ | 23.92 | — |

[Additional comparison results](https://drive.google.com/file/d/1R-X_KsVxttoID0Q0HnCcBpNNUwb8-tDi/view?usp=drive_link)

### Configuration snapshot

The committed DroneVehicle working configuration uses semi-supervised learning from epoch index **5**, Stage 2 from **15**, Stage 3 from **35**, and **100** total epochs. The manuscript describes `K₁/K₂/K₃/K₄ = 20/10/15/20`, corresponding to boundaries **20/30/45** and **65** total epochs. This update preserves the local working configuration and training implementation; it does not claim that the defaults exactly reproduce the paper-reported run.

The main configuration, model, optimizer, and reader files are under [`configs/DA-DPDETR`](DA-DPDETR-Prominent_Poistion_Shift/configs/DA-DPDETR). Use `tools/train_DAOD_no_flip_supression.py` as the primary training entry; older experimental trainers are retained for reference.

## Citation

```bibtex
@misc{jin2025dodsa,
  title         = {DOD-SA: Infrared-Visible Decoupled Object Detection with Single-Modality Annotations},
  author        = {Jin, Hang and others},
  year          = {2025},
  eprint        = {2508.10445},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2508.10445}
}
```

## Acknowledgements

Built on [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection), [DPDETR](https://github.com/gjj45/DPDETR), RT-DETR, and DINO. Source files retain their upstream attribution and license notices.
