# DOD-SA

**基于单模态标注的红外—可见光解耦目标检测**

[论文](https://arxiv.org/abs/2508.10445) · [English](README.md)

DOD-SA 利用单一训练模态的标注，学习红外与可见光目标各自的位置。方法基于 PaddleDetection 和 DPDETR，包含单模态／双模态协同教师—学生网络、渐进式自调节训练策略（PaST）和伪标签分配器（PLA）。

![DOD-SA 方法概览](https://github.com/user-attachments/assets/d8b1e71d-4468-4b9e-b46c-56180035408c)

## 选择代码版本

两个目录是独立的 Python 项目，各自包含 `ppdet`、`configs` 和 `tools`。进入对应目录后再运行命令。

| 目录 | 边界框类型 | 数据集 | 使用说明 |
| --- | --- | --- | --- |
| [`DA-DPDETR-Prominent_Poistion_Shift`](DA-DPDETR-Prominent_Poistion_Shift) | 旋转框 OBB | DroneVehicle | [快速开始](DA-DPDETR-Prominent_Poistion_Shift/README.md) |
| [`DA-DPDETR-Prominent_Position_Shift-notheta`](DA-DPDETR-Prominent_Position_Shift-notheta) | 水平框 HBB | FLIR、CVC-14、KAIST | [快速开始](DA-DPDETR-Prominent_Position_Shift-notheta/README.md) |
| [`evaluation_script`](evaluation_script) | 行人检测评估 | CVC-14、KAIST | [评估说明](#评估与推理) |

为兼容已有使用方式，保留目录原有拼写；上述两个目录下面没有额外的 `DA-DPDETR/` 层级。

## 环境安装

本次代码导入、配置加载和主要命令行入口检查使用：**Python 3.8.20、PaddlePaddle GPU 2.5.2、NumPy 1.23.5、OpenCV 4.6.0.66**。这些检查不等同于重新完成整套训练实验。

```bash
git clone https://github.com/Hang-J/DOD-SA.git
cd DOD-SA/DA-DPDETR-Prominent_Poistion_Shift
```

先安装[与本机 CUDA 匹配的 PaddlePaddle](https://www.paddlepaddle.org.cn/install/quick)，再安装当前版本的依赖：

```bash
python -m pip install -r requirements.txt
```

旋转框训练需要按[说明](DA-DPDETR-Prominent_Poistion_Shift/ppdet/ext_op/README.md)编译旋转框算子。[多尺度可变形注意力算子](DA-DPDETR-Prominent_Poistion_Shift/ppdet/modeling/transformers/ext_op/README.md)的源码和安装说明也已保留。自定义算子应在自己的 Python、PaddlePaddle、CUDA 环境中编译。

训练脚本会优先导入所在项目的代码，直接运行这些脚本不需要额外执行 `pip install -e .`。

## 数据与初始化权重

沿用仓库提供的数据下载地址：

| 数据集 | 下载 | 数据配置 |
| --- | --- | --- |
| DroneVehicle | [Google Drive](https://drive.google.com/file/d/1GLwW93BTqaaB_IJ96X_3oNO0RJgfqdR-/view?usp=drive_link) | [OBB 配置](DA-DPDETR-Prominent_Poistion_Shift/configs/datasets/rbox_detection_drone-vechal_paired.yml) |
| FLIR | [Google Drive](https://drive.google.com/file/d/1oZM_92-AYNflklvFlTUJUqUAAzBPX96f/view?usp=drive_link) | [HBB 数据块](DA-DPDETR-Prominent_Position_Shift-notheta/configs/datasets/coco_detection_kaist_paired.yml) |
| CVC-14 | [Google Drive](https://drive.google.com/file/d/1Lcfm-baMqW2A3pYgCogBgWv0eXwnXUaJ/view?usp=drive_link) | [HBB 数据块](DA-DPDETR-Prominent_Position_Shift-notheta/configs/datasets/coco_detection_kaist_paired.yml) |
| KAIST | [Google Drive](https://drive.google.com/file/d/1vI82_bOGS82vvtn9zroNs6v7yGfg18nY/view?usp=drive_link) | [HBB 数据块](DA-DPDETR-Prominent_Position_Shift-notheta/configs/datasets/coco_detection_kaist_paired.yml) |

将配置中的 `dataset_dir`、图像目录及标注文件名改为自己的路径。当前基准数据读取器需要成对的标注 JSON 输入，具体文件组织见各版本说明。HBB 配置中只启用需要的数据集块；默认启用 CVC-14，通过交换数据流名称使用 VIS 标注训练。

初始化权重：[ResNet-50](https://drive.google.com/file/d/1fvGWHRctR8q1LOrjQppp564xCmUw9qjz/view?usp=drive_link) · [RT-DETR](https://drive.google.com/file/d/1_evLYQ8OSCDbBOTDcalUNzVRixSAVEZ1/view?usp=drive_link)。它们用于模型初始化，不是完整训练后的 DOD-SA checkpoint。

## 训练 DroneVehicle

在 `DA-DPDETR-Prominent_Poistion_Shift` 目录运行：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train_DAOD_no_flip_supression.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --eval
```

如需使用本地骨干权重，增加 `-o pretrain_weights=/path/to/ResNet50_vd_ssld_v2_pretrained.pdparams`。断点续训增加 `-r /path/to/checkpoint`。

主要入口默认使用逻辑设备 `gpu:0`，可配合 `CUDA_VISIBLE_DEVICES` 选择物理显卡；增加 `-o device=gpu:1` 可使用第二张可见逻辑显卡。这里介绍的是当前单卡分阶段训练流程。

## 评估与推理

当前 OBB 保存逻辑中，`.pdparams` 对应学生权重，`.pdema` 对应 EMA 教师权重。独立评估时显式选择 checkpoint，`test_cfg.inference_on` 不会自动替你切换权重文件。

```bash
CUDA_VISIBLE_DEVICES=0 python tools/eval_multi_DAOD.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  -o weights=/path/to/best_model.pdema
```

上述命令将 IR 输出与 `EvalDataset` 中的 IR 标注比较。当前独立评估入口没有 VIS 输出选择参数；评估 VIS 需要将成对预测中的 VIS 框与 VIS 真实标注配套使用，仅更换标注文件不会切换模型输出。

成对图像推理：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/multi_infer_paired_DAOD.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --infer_vis_dir=/path/to/val/valimg \
  --infer_ir_dir=/path/to/val/valimgr \
  --output_dir=outputs/paired_predictions \
  -o weights=/path/to/best_model.pdema
```

OBB 推理脚本按 DroneVehicle 数字文件名排序；换用自己的图像命名规则时，需要调整相应排序代码。

FLIR、CVC-14 和 KAIST 使用 [HBB 版本说明](DA-DPDETR-Prominent_Position_Shift-notheta/README.md)，在其项目目录运行对应入口，并核对训练标注模态与测试标注模态。

HBB 检测器的 COCO 评估输出 AP；论文中的行人结果使用对数平均漏检率 **MR⁻²**，应使用仓库根目录的行人评估脚本：

```bash
python evaluation_script/eval_cvc14.py --help
python evaluation_script/evaluation_script.py --help
```

CVC-14 的 COCO 格式预测结果示例：

```bash
python evaluation_script/eval_cvc14.py \
  --gt evaluation_script/CVC-14_val_ir_coco_paired.json \
  --result /path/to/ir_bbox.json
```

KAIST 通过 `--annFile` 和 `--rstFiles` 指定真实标注及预测文件。对比结果前，应统一模态、图像 ID、图像尺度和测试子集协议。

## 论文报告结果

以下是论文报告值，不是本次仓库更新重新测得的结果。数值单位为百分比；↑ 越高越好，↓ 越低越好。

| 数据集 | 训练标注 | 指标 | IR | VIS |
| --- | --- | --- | ---: | ---: |
| DroneVehicle | IR | mAP₅₀ ↑ | 80.41 | 78.87 |
| DroneVehicle | VIS | mAP₅₀ ↑ | 77.96 | 78.19 |
| FLIR | IR | mAP₅₀ ↑ | 85.2 | — |
| FLIR | IR | mAP₇₅ ↑ | 44.5 | — |
| FLIR | IR | mAP₅₀:₉₅ ↑ | 46.8 | — |
| CVC-14 | VIS | MR⁻² ↓ | 23.1 | 12.3 |
| KAIST | IR | MR⁻² ↓ | 23.92 | — |

[其他对比结果](https://drive.google.com/file/d/1R-X_KsVxttoID0Q0HnCcBpNNUwb8-tDi/view?usp=drive_link)

### 当前配置说明

当前提交的 DroneVehicle 工作配置为：从 epoch 索引 **5** 开始半监督学习，**15** 进入 Stage 2，**35** 进入 Stage 3，总计 **100** 个 epoch。论文描述的 `K₁/K₂/K₃/K₄ = 20/10/15/20` 对应阶段边界 **20/30/45**，总计 **65** 个 epoch。本次更新保留本地工作配置和训练实现，不将默认设置标为论文实验的精确复现配置。

主配置、模型、优化器与数据增强配置位于 [`configs/DA-DPDETR`](DA-DPDETR-Prominent_Poistion_Shift/configs/DA-DPDETR)。主训练入口为 `tools/train_DAOD_no_flip_supression.py`；旧实验训练器保留供参考。

## 引用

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

## 致谢

本项目基于 [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection)、[DPDETR](https://github.com/gjj45/DPDETR)、RT-DETR 和 DINO。源文件保留上游署名及许可证声明。
