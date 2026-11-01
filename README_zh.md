<div align="center">

# DOD-SA

### 基于单模态标注的红外—可见光解耦目标检测

Hang Jin、Chenqiang Gao、Junjie Guo、Fangcen Liu、<br>Qinyao Chang、Kanghui Tian、Deyu Meng

[![arXiv](https://img.shields.io/badge/arXiv-2508.10445-b31b1b.svg)](https://arxiv.org/abs/2508.10445)
[![PaddlePaddle](https://img.shields.io/badge/Framework-PaddlePaddle-0052CC.svg)](https://www.paddlepaddle.org.cn/)
[![English](https://img.shields.io/badge/README-English-blue.svg)](README.md)

[**论文**](https://arxiv.org/abs/2508.10445) · [**PDF**](https://arxiv.org/pdf/2508.10445) · [**主要结果**](#主要结果) · [**快速开始**](#快速开始) · [**引用**](#引用)

</div>

**单模态标注，双模态独立定位。**

这是 **DOD-SA** 的官方实现。DOD-SA 面向仅有一个模态训练标注的红外—可见光目标检测：输入成对图像，分别预测目标在两个模态中的边界框，以处理红外与可见光图像之间的目标位置偏移。

<p align="center">
  <img src="DA-DPDETR-Prominent_Poistion_Shift/assets/framework.jpg" alt="DOD-SA 框架：协同教师—学生网络、渐进式训练与伪标签分配" width="100%">
</p>

## 方法概览

DOD-SA 通过三个组件，将单模态标注监督扩展到双模态解耦检测：

- **CoSD-TSNet：单模态与双模态协同教师—学生网络。** 两类分支协同学习，利用已有模态标注，为另一模态生成监督。
- **PaST：渐进式自调节训练策略。** 从单模态学习开始，逐步过渡到单模态指导双模态训练，再进行双模态自提升。
- **PLA：伪标签分配器。** 结合伪标签筛选、形状感知匹配与动态标签校正，建立并持续更新跨模态目标对应关系。

仓库包含 **DroneVehicle** 上的旋转框检测实现，以及 **FLIR、CVC-14、KAIST** 上的水平框检测实现。网络结构和代码对应关系见[方法说明](DA-DPDETR-Prominent_Poistion_Shift/docs/method_zh.md)。

## 主要结果

| 数据集 | 标注模态 | 指标 | 红外 IR | 可见光 VIS |
| :--- | :---: | :--- | ---: | ---: |
| DroneVehicle | IR | mAP50 ↑ | **80.41** | **78.87** |
| DroneVehicle | VIS | mAP50 ↑ | **77.96** | **78.19** |
| FLIR | IR | mAP50 ↑ | **85.2** | — |
| FLIR | IR | mAP75 ↑ | **44.5** | — |
| FLIR | IR | mAP50:95 ↑ | **46.8** | — |
| CVC-14 | VIS | MR⁻² ↓ | **23.1** | **12.3** |
| KAIST | IR | MR⁻² ↓ | **23.92** | — |

以上为论文报告结果，数值单位为百分比。↑ 越高越好；↓ 越低越好。MR 结果采用论文中的 Reasonable 子集评估协议。

[更多对比结果](https://drive.google.com/file/d/1R-X_KsVxttoID0Q0HnCcBpNNUwb8-tDi/view?usp=drive_link)

## 快速开始

### 安装

先安装[与 CUDA 环境匹配的 PaddlePaddle GPU 版本](https://www.paddlepaddle.org.cn/install/quick)，然后执行：

```bash
git clone https://github.com/Hang-J/DOD-SA.git
cd DOD-SA/DA-DPDETR-Prominent_Poistion_Shift
python -m pip install -r requirements.txt

# 编译 DroneVehicle 所需的旋转框算子。
cd ppdet/ext_op
python setup.py install
cd ../..
```

参考环境和自定义算子说明见[安装文档](DA-DPDETR-Prominent_Poistion_Shift/docs/installation_zh.md)。

### 数据集与初始化权重

| 数据集 | 检测任务 | 代码版本 | 下载 |
| :--- | :--- | :---: | :---: |
| DroneVehicle | 旋转框车辆检测 | [OBB](DA-DPDETR-Prominent_Poistion_Shift) | [Google Drive](https://drive.google.com/file/d/1GLwW93BTqaaB_IJ96X_3oNO0RJgfqdR-/view?usp=drive_link) |
| FLIR | 水平框目标检测 | [HBB](DA-DPDETR-Prominent_Position_Shift-notheta) | [Google Drive](https://drive.google.com/file/d/1oZM_92-AYNflklvFlTUJUqUAAzBPX96f/view?usp=drive_link) |
| CVC-14 | 行人检测 | [HBB](DA-DPDETR-Prominent_Position_Shift-notheta) | [Google Drive](https://drive.google.com/file/d/1Lcfm-baMqW2A3pYgCogBgWv0eXwnXUaJ/view?usp=drive_link) |
| KAIST | 行人检测 | [HBB](DA-DPDETR-Prominent_Position_Shift-notheta) | [Google Drive](https://drive.google.com/file/d/1vI82_bOGS82vvtn9zroNs6v7yGfg18nY/view?usp=drive_link) |

初始化权重：[ResNet-50](https://drive.google.com/file/d/1fvGWHRctR8q1LOrjQppp564xCmUw9qjz/view?usp=drive_link) · [RT-DETR](https://drive.google.com/file/d/1_evLYQ8OSCDbBOTDcalUNzVRixSAVEZ1/view?usp=drive_link)。

以 DroneVehicle 为例，下载成对图像和标注后，修改 [`rbox_detection_drone-vechal_paired.yml`](DA-DPDETR-Prominent_Poistion_Shift/configs/datasets/rbox_detection_drone-vechal_paired.yml) 中的数据路径。目录结构与标注格式见[数据准备文档](DA-DPDETR-Prominent_Poistion_Shift/docs/data_preparation_zh.md)。

### 训练

在 OBB 实现目录中运行：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train_DAOD_no_flip_supression.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --eval
```

### 评估与推理

在 DroneVehicle 上评估红外检测结果：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/eval_multi_DAOD.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  -o weights=/path/to/best_model.pdema
```

对成对的红外与可见光图像生成检测可视化：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/multi_infer_paired_DAOD.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --infer_vis_dir=/path/to/visible \
  --infer_ir_dir=/path/to/infrared \
  --output_dir=outputs/predictions \
  -o weights=/path/to/best_model.pdema
```

检查点、断点续训、VIS 评估，以及 FLIR、CVC-14、KAIST 的使用方式见[训练与评估文档](DA-DPDETR-Prominent_Poistion_Shift/docs/usage_zh.md)。

## 使用文档

| 文档 | 内容 |
| :--- | :--- |
| [方法与代码结构](DA-DPDETR-Prominent_Poistion_Shift/docs/method_zh.md) | 网络结构、训练阶段、伪标签分配和代码索引 |
| [安装指南](DA-DPDETR-Prominent_Poistion_Shift/docs/installation_zh.md) | 环境、依赖与自定义算子 |
| [数据准备](DA-DPDETR-Prominent_Poistion_Shift/docs/data_preparation_zh.md) | 数据下载、目录组织、标注格式和模态对应 |
| [训练与评估](DA-DPDETR-Prominent_Poistion_Shift/docs/usage_zh.md) | 训练、检查点、评估与成对图像推理 |
| [技术参考](DA-DPDETR-Prominent_Poistion_Shift/docs/technical_reference_zh.md) | 配置说明、复现注意事项和常见问题 |

使用问题和错误反馈请提交 [Issue](https://github.com/Hang-J/DOD-SA/issues)。

## 引用

如果本项目对你的研究有帮助，欢迎引用：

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

## 致谢

本项目基于 [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection)、[DPDETR](https://github.com/gjj45/DPDETR)、[RT-DETR](https://github.com/lyuwenyu/RT-DETR) 和 [DINO](https://github.com/IDEA-Research/DINO) 构建。感谢这些项目作者的开源贡献。
