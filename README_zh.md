# DOD-SA

## 基于单模态标注的红外—可见光解耦目标检测

**Hang Jin、Chenqiang Gao、Junjie Guo、Fangcen Liu、Qinyao Chang、Kanghui Tian、Deyu Meng**

[论文](https://arxiv.org/abs/2508.10445) · [论文 PDF](https://arxiv.org/pdf/2508.10445) · [English](README.md) · [GitHub](https://github.com/Hang-J/DOD-SA)

DOD-SA 研究仅有一个训练模态标注时的红外—可见光目标检测。模型学习同一目标在红外图像与可见光图像中的独立位置，以处理两种模态之间的空间错位。

方法包含三个主要部分：**单模态与双模态协同教师—学生网络（CoSD-TSNet）**、**渐进式自调节训练策略（PaST）**、**伪标签分配器（PLA）**。代码基于 PaddleDetection、RT-DETR 和 DPDETR 实现。

![DOD-SA 方法框架](https://github.com/user-attachments/assets/d8b1e71d-4468-4b9e-b46c-56180035408c)

## 目录

- [方法概览](#方法概览)
- [版本选择与代码结构](#版本选择与代码结构)
- [安装与环境](#安装与环境)
- [数据准备](#数据准备)
- [配置文件与参数](#配置文件与参数)
- [训练](#训练)
- [输出文件与检查点](#输出文件与检查点)
- [评估](#评估)
- [成对图像推理](#成对图像推理)
- [FLIR、CVC-14 与 KAIST](#flircvc-14-与-kaist)
- [论文报告结果](#论文报告结果)
- [复现说明](#复现说明)
- [常见问题](#常见问题)
- [引用与致谢](#引用与致谢)

## 方法概览

### 任务设定

每个样本包含一张红外图像和一张可见光图像。以 IR 标注设定为例，目标训练监督由 IR 真实标注和挖掘得到的 VIS 伪标签组成。推理时，双模态解耦分支输出目标类别及各模态独立的边界框。

两个输出框允许有不同的中心位置，适用于目标运动、采集时间差和传感器视差导致的错位。使用 VIS 标注时，标注模态与未标注模态的角色相应交换。

### 协同教师—学生网络

| 组件 | 作用 | 代码对应 |
| --- | --- | --- |
| IR / VIS 图像流 | 提取各模态多尺度特征 | 两套 ResNet 与 HybridEncoder |
| SM-Branch | 学习单模态检测并产生初始伪标签 | `transformer_single`、`detr_head_single` |
| DMD-Branch | 融合双模态特征并分别预测位置 | `transformer_DPDETR`、`detr_head_DPDETR` |
| EMA 教师 | 随学生更新，提供伪标签监督 | `SimpleModelEMA` |

主要模型为 [`DAMSDET_Rotate_Paired_DAOD`](DA-DPDETR-Prominent_Poistion_Shift/ppdet/modeling/architectures/damsdet_rotate.py)。`infer_paired` 前向路径使用 DMD-Branch；模型对象仍包含训练模块，统计参数量时应明确采用的口径。

### 渐进式训练

论文描述的训练流程分为三个阶段：

```mermaid
flowchart LR
    A["Stage 1：单模态分支训练"] --> B["Stage 2：单模态指导双模态分支"]
    B --> C["Stage 3：双模态分支自提升"]
    C --> D["推理：分别输出 IR 与 VIS 框"]
```

Stage 1 包含标注模态的纯监督预热，以及单模态教师—学生学习；Stage 2 引入双模态解耦检测分支，同时保留单模态监督；Stage 3 使用双模态教师指导双模态学生进一步优化。

当前工作实现和论文的精确训练设置需要区分，详见[复现说明](#复现说明)。

### 伪标签分配

PLA 由三个组件组成：

1. **PLF：伪标签筛选。** 根据批次内教师检测置信度的统计量确定自适应阈值。
2. **SDLM：形状感知的双模态标签匹配。** 在标注框附近搜索候选，并依据形状相似性建立对应。
3. **DLC：动态标签校正。** 维护历史标签对，在当前预测缺失时保留已有监督。

当前 OBB 匹配实现先对齐候选框中心以计算 IoU，再在局部搜索区域中进行贪心一对一匹配；历史标签对保存在 `vis_gt_data`。具体逻辑见 [`paired_label_processing()`](DA-DPDETR-Prominent_Poistion_Shift/ppdet/engine/trainer_DAOD_no_flip_supression.py)。

## 版本选择与代码结构

| 实现 | 数据集 | 边界框形式 | 说明 |
| --- | --- | --- | --- |
| OBB | DroneVehicle | 旋转框／四边形 | 本文档的主要训练与推理命令 |
| HBB | FLIR、CVC-14、KAIST | 水平框 | [HBB 使用说明](DA-DPDETR-Prominent_Position_Shift-notheta/README.md) |

GitHub 仓库保留原目录名 `DA-DPDETR-Prominent_Poistion_Shift` 和 `DA-DPDETR-Prominent_Position_Shift-notheta`。它们是两个独立 Python 项目，每个目录下直接包含代码，没有额外的 `DA-DPDETR/` 层级。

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

OBB 版本的主要文件：

| 文件 | 作用 |
| --- | --- |
| [`tools/train_DAOD_no_flip_supression.py`](DA-DPDETR-Prominent_Poistion_Shift/tools/train_DAOD_no_flip_supression.py) | 主训练与续训入口 |
| [`tools/eval_multi_DAOD.py`](DA-DPDETR-Prominent_Poistion_Shift/tools/eval_multi_DAOD.py) | 独立 IR 评估入口 |
| [`tools/multi_infer_paired_DAOD.py`](DA-DPDETR-Prominent_Poistion_Shift/tools/multi_infer_paired_DAOD.py) | 成对图像推理与可视化 |
| [`ppdet/engine/trainer_DAOD_no_flip_supression.py`](DA-DPDETR-Prominent_Poistion_Shift/ppdet/engine/trainer_DAOD_no_flip_supression.py) | 阶段切换、教师预测、PLA 与优化 |
| [`ppdet/modeling/architectures/damsdet_rotate.py`](DA-DPDETR-Prominent_Poistion_Shift/ppdet/modeling/architectures/damsdet_rotate.py) | 单模态及双模态前向路径 |
| [`ppdet/modeling/transformers/dpdetr_transformer.py`](DA-DPDETR-Prominent_Poistion_Shift/ppdet/modeling/transformers/dpdetr_transformer.py) | 单模态及解耦双模态解码器 |
| [`ppdet/modeling/losses/detr_loss.py`](DA-DPDETR-Prominent_Poistion_Shift/ppdet/modeling/losses/detr_loss.py) | 分类、边界框与角度损失 |
| [`ppdet/optimizer/ema.py`](DA-DPDETR-Prominent_Poistion_Shift/ppdet/optimizer/ema.py) | 教师权重的指数移动平均 |

当前版本以上述三个命令行入口为准。通用训练／导出脚本和旧实验训练器是历史文件，不能直接替代当前分阶段训练器。

## 安装与环境

### 本次检查使用的环境

| 组件 | 版本 |
| --- | --- |
| Python | 3.8.20 |
| PaddlePaddle GPU | 2.5.2 |
| NumPy | 1.23.5 |
| OpenCV | 4.6.0.66 |

这些版本用于导入、配置加载和命令行入口检查。本次文档更新没有重新验证完整训练、自定义 CUDA 算子的全新编译，以及检查点恢复后的逐步数值一致性。

### 安装依赖

```bash
git clone https://github.com/Hang-J/DOD-SA.git
cd DOD-SA/DA-DPDETR-Prominent_Poistion_Shift
```

若已经打开独立的本地代码副本，进入直接包含 `configs`、`ppdet`、`tools` 的目录即可。

先安装[与本机 CUDA 环境匹配的 PaddlePaddle](https://www.paddlepaddle.org.cn/install/quick)，再安装项目依赖：

```bash
python -m pip install -r requirements.txt
```

依赖文件为 [`requirements.txt`](DA-DPDETR-Prominent_Poistion_Shift/requirements.txt)。脚本会把当前项目加入 `sys.path`，直接运行本文命令不需要额外执行 `pip install -e .`。

### 编译自定义算子

在当前 Python 环境中编译旋转框相关算子：

```bash
cd ppdet/ext_op
python setup.py install
cd ../..
```

具体说明见[旋转框算子安装文档](DA-DPDETR-Prominent_Poistion_Shift/ppdet/ext_op/README.md)。

仓库还保留了可选的多尺度可变形注意力自定义算子源码：

```bash
cd ppdet/modeling/transformers/ext_op
python setup_ms_deformable_attn_op.py install
cd ../../../..
```

算子检查方式见[可变形注意力说明](DA-DPDETR-Prominent_Poistion_Shift/ppdet/modeling/transformers/ext_op/README.md)。请针对自己的环境编译，避免直接复用其他机器的 `build/` 或 `.so` 文件。

### 检查安装

```bash
python -c "import paddle, ppdet; print(paddle.__version__); print(ppdet.__file__)"
python tools/train_DAOD_no_flip_supression.py --help
python tools/eval_multi_DAOD.py --help
python tools/multi_infer_paired_DAOD.py --help
```

打印出的 `ppdet` 路径应指向当前选择的实现。

## 数据准备

### 下载地址

沿用项目原有数据集和初始化权重下载地址：

| 数据集 | 下载 | 论文实验中的训练标注模态 |
| --- | --- | --- |
| DroneVehicle | [Google Drive](https://drive.google.com/file/d/1GLwW93BTqaaB_IJ96X_3oNO0RJgfqdR-/view?usp=drive_link) | IR 或 VIS |
| FLIR | [Google Drive](https://drive.google.com/file/d/1oZM_92-AYNflklvFlTUJUqUAAzBPX96f/view?usp=drive_link) | IR |
| CVC-14 | [Google Drive](https://drive.google.com/file/d/1Lcfm-baMqW2A3pYgCogBgWv0eXwnXUaJ/view?usp=drive_link) | VIS |
| KAIST | [Google Drive](https://drive.google.com/file/d/1vI82_bOGS82vvtn9zroNs6v7yGfg18nY/view?usp=drive_link) | IR |

初始化权重：[ResNet-50](https://drive.google.com/file/d/1fvGWHRctR8q1LOrjQppp564xCmUw9qjz/view?usp=drive_link) · [RT-DETR](https://drive.google.com/file/d/1_evLYQ8OSCDbBOTDcalUNzVRixSAVEZ1/view?usp=drive_link)。

初始化权重不包含完整训练后的 DOD-SA 检测器。大型权重、数据集和实验输出不加入 Git 源代码提交。

### DroneVehicle 目录结构

```text
rbox_Drone_Vehicle/
├── train/
│   ├── trainimg/                       # VIS 图像
│   └── trainimgr/                      # IR 图像
├── val/
│   ├── valimg/                         # VIS 图像
│   └── valimgr/                        # IR 图像
├── train_vis_segmentation_paired.json
├── train_ir_segmentation_paired.json
├── val_vis_segmentation_paired.json
├── val_ir_segmentation_paired.json
└── label_list.txt
```

编辑 [`configs/datasets/rbox_detection_drone-vechal_paired.yml`](DA-DPDETR-Prominent_Poistion_Shift/configs/datasets/rbox_detection_drone-vechal_paired.yml)，按实际使用情况更新 **TrainDataset、EvalDataset、EvalDataset2、TestDataset** 的 `dataset_dir`，同时核对图像子目录和 JSON 文件名。配置中的绝对数据路径来自开发环境，需要替换成自己的路径。

论文预处理后的划分包含 17,990 对训练图像和 1,469 对测试图像。默认读取器会过滤空样本，因此实际加载的记录数可能小于 JSON 的图像总数。

### 标注格式

OBB 读取器使用包含四边形标注的 COCO 风格 JSON。最小示例为：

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

其中 `bbox` 使用 COCO 的 `[x, y, width, height]`，`segmentation` 保存旋转四边形。示例只展示一个类别，实际 DroneVehicle 配置包含五类。IR/VIS JSON 应保持原有类别 ID 和目标配对顺序；内部旋转框角度使用弧度，并遵循代码中的 OpenCV 风格转换。

当前基准读取器需要两个模态的 JSON 和配对多边形，并包含成对几何筛选。论文的单模态标注任务设定与当前数据文件接口需要区分；直接删除 VIS JSON 不是当前实现支持的 IR 监督启动方式。

### 模态角色

默认 OBB 配置中，`ir_*` 为有标注的物理 IR 流，`vis_*` 为物理 VIS 流。若进行 VIS 标注实验，需要在相关数据块中一致地交换图像目录与标注角色。只修改评估标注路径，不会改变模型输出的模态。

## 配置文件与参数

### 配置文件作用

| 配置文件 | 控制内容 |
| --- | --- |
| [主配置](DA-DPDETR-Prominent_Poistion_Shift/configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml) | 阶段边界、EMA、监督相关设置 |
| [模型配置](DA-DPDETR-Prominent_Poistion_Shift/configs/DA-DPDETR/_base_/damsdet_r_paired_DAOD_r50vd.yml) | 骨干、编码器、解码器、损失与匹配 |
| [优化器配置](DA-DPDETR-Prominent_Poistion_Shift/configs/DA-DPDETR/_base_/optimizer_6x.yml) | 训练轮数、学习率、预热与 AdamW |
| [读取器配置](DA-DPDETR-Prominent_Poistion_Shift/configs/DA-DPDETR/_base_/rtdetr_r_DAOD_reader.yml) | 图像预处理、增强与 batch |
| [数据集配置](DA-DPDETR-Prominent_Poistion_Shift/configs/datasets/rbox_detection_drone-vechal_paired.yml) | 图像目录、JSON 文件与类别 |
| [运行配置](DA-DPDETR-Prominent_Poistion_Shift/configs/runtime.yml) | 保存目录、日志与快照频率 |

主配置通过 `_BASE_` 继承基础文件；主文件中的同名值可以覆盖基础值，命令行 `-o` 可进一步覆盖配置项。

### 网络参数

| 参数 | 当前 OBB 设置 |
| --- | --- |
| 骨干 | 两套 ResNet-50-vd |
| 特征步长／隐藏维度 | 8、16、32／256 |
| HybridEncoder 层数／FFN 维度 | 1／1024 |
| 解码器层数／注意力头数 | 6／8 |
| 目标查询数／返回检测数量 | 300／300 |
| 解码器 FFN 维度／dropout | 1024／0 |
| 去噪查询数量设置 | 100 |
| 类别／框／角度噪声尺度 | 0.5／1.0／0.03 |
| 分类／L1／ProbIoU 损失权重 | 1／5／2 |
| 角度损失权重 | 0.05 |
| Hungarian 分类／框／IoU 匹配权重 | 2／5／2 |
| 辅助层损失／VFL | 开启／开启 |

### 优化与教师参数

| 参数 | 当前 OBB 设置 |
| --- | --- |
| 优化器／权重衰减 | AdamW／`1e-4` |
| 主学习率 | `1e-4` |
| 学习率预热 | 2,000 step，起始比例 0.001 |
| 主学习率变化 | `1e-7 → 1e-4 → 1e-5` |
| 骨干各 stage 学习率倍数 | 0.1 |
| 学习率下降 | 第 60 epoch，乘以 0.1 |
| 梯度全局范数裁剪 | 0.1 |
| batch size／数据进程数 | 4／8 |
| 教师实现／EMA 衰减 | `SimpleModelEMA`／`0.9999` |
| EMA 起始 epoch 索引 | 4；首次以 decay=0 复制学生 |
| 总训练轮数 | 100 |

`use_simple_ema: True` 选择固定衰减的教师实现；模型基础配置中的 `ema_decay_type: exponential` 不会改变此时实际使用的 EMA 更新方式。

### 数据增强

| 操作 | 当前设置 |
| --- | --- |
| 缩放 | 目标范围 640×640，保持宽高比 |
| batch 补齐 | 尺寸为 32 的倍数 |
| 归一化均值／标准差 | `[0.485, 0.456, 0.406]`／`[0.229, 0.224, 0.225]` |
| 成对水平翻转 | 概率 0.5 |
| 第一组旋转 | 从 0°、90°、180°、−90° 中选择 |
| 额外旋转 | 以 0.5 概率选择 30° 或 60° |
| 颜色扰动 | 概率 0.8；亮度／对比度／饱和度 0.4，色调 0.1 |
| 高斯模糊 | 概率 0.5，sigma 为 0.1–2.0 |
| 灰度变换 | 概率 0.2 |
| 随机擦除 | 三次处理，概率分别为 0.7／0.5／0.3 |
| 成对小框过滤 | 变换后的最短边阈值为 2 像素 |

保持宽高比意味着 640×640 是目标范围，不代表补齐前的所有输入都是正方形。

## 训练

以下 OBB 命令均在直接包含 `tools`、`configs`、`ppdet` 的项目目录运行。

### 开启训练内验证

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train_DAOD_no_flip_supression.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --eval \
  -o save_dir=outputs/dronevehicle
```

基础模型配置包含可下载的 ResNet-50 预训练权重地址。若希望显式使用本地文件：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train_DAOD_no_flip_supression.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --eval \
  -o pretrain_weights=/path/to/ResNet50_vd_ssld_v2_pretrained.pdparams \
     save_dir=outputs/dronevehicle
```

### 显卡选择与固定种子

`CUDA_VISIBLE_DEVICES=2` 会把物理 GPU 2 映射为当前进程中的逻辑 `gpu:0`。主入口默认使用逻辑 `gpu:0`；暴露多张显卡时，可用 `-o device=gpu:1` 选择第二张可见逻辑显卡。

增加 `--enable_ce` 会调用入口中的 seed=0 设置路径；它不等同于保证所有 GPU 操作逐位确定。本文介绍当前单卡分阶段训练流程，不将该训练器描述为已经验证的多卡启动方案。

### 当前阶段划分

配置中的 epoch 索引从 0 开始：

| epoch 索引 | 当前训练操作 | 轮数 |
| --- | --- | ---: |
| 0–4 | SM-Branch 标注模态预热 | 5 |
| 5–14 | SM-Branch 教师—学生学习 | 10 |
| 15–34 | SM-Branch 指导 DMD-Branch | 20 |
| 35–99 | DMD-Branch 自提升 | 65 |

若按第 1 轮开始计数，Stage 2 从第 16 轮开始。当前配置与论文的阶段长度不同，使用默认值进行论文对比前，应先阅读复现说明。

### 断点续训

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train_DAOD_no_flip_supression.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --eval \
  -r outputs/dronevehicle/damsdet_r_paired_DAOD_r50vd_6x/14 \
  -o save_dir=outputs/dronevehicle
```

使用实际存在的 checkpoint 前缀，并保留配套文件。训练器还会尝试从同目录读取 `vis_gt_data_<start_epoch-1>.pdparams`，历史标签对也是训练状态的一部分。跨历史实现移动检查点时，应核对学生／教师权重和优化器的恢复关系；本次更新没有验证续训的逐步等价性。

## 输出文件与检查点

使用上面的 `save_dir` 时，输出结构大致为：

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

实际文件取决于是否开启验证以及训练进行到哪一轮。

| 文件 | 当前主 OBB 保存路径中的含义 |
| --- | --- |
| `.pdparams` | 学生模型权重 |
| `.pdema` | EMA 教师权重 |
| `.pdopt` | 优化器、调度器状态及保存轮次 |
| `vis_gt_data_*.pdparams` | 动态 VIS 标签对集合 |
| `terminal.log` | 保存在 `save_dir` 下的终端输出 |

初始化权重、标签集合和完整检测器权重可能共享 `.pdparams` 后缀，应结合文件内容及用途区分。当前预训练加载器在选择 `.pdema` 时仍检查配套 `.pdparams` 路径是否存在，因此应保留同前缀文件。

## 评估

### DroneVehicle 的 IR mAP

```bash
CUDA_VISIBLE_DEVICES=0 python tools/eval_multi_DAOD.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --classwise \
  --output_eval=outputs/eval_ir \
  -o weights=/path/to/best_model.pdema
```

该命令将 IR 预测与 `EvalDataset` 指定的 IR 真实标注比较。旋转框评估器默认采用 IoU=0.5、11 点 AP 插值。`--output_eval` 用于保存预测；未提供逐图像路径映射时，通常写入 `bbox.json`。

评估学生时，显式指定对应 `.pdparams` 文件。独立评估路径会把所选文件加载到评估模型中，仅设置 `test_cfg.inference_on: teacher` 不会自动选择 EMA 权重文件。

### VIS 评估

当前独立 OBB 评估入口没有选择 VIS 输出的参数。计算 VIS 指标时，应将**成对预测中的 VIS 框**与相应 VIS 真实标注配套计算，并使用同样的旋转框评估协议。只更改 `EvalDataset.anno_path`、同时继续输出 IR 框，会形成错误的预测／标注配对。

成对前向返回 `bbox_vis`、`bbox_ir` 和 `bbox_num`。需要保持输出模态、图像 ID 与原图坐标系对应。

### 指标口径

| 数据集 | 论文使用指标 | 优劣方向 |
| --- | --- | --- |
| DroneVehicle | IoU=0.5 的旋转框 mAP | 越高越好 |
| FLIR | mAP50、mAP75、COCO 风格 mAP50:95 | 越高越好 |
| CVC-14 | Reasonable 子集的对数平均漏检率 MR⁻² | 越低越好 |
| KAIST | 按光照、尺度、遮挡子集计算 MR⁻² | 越低越好 |

旋转框 JSON 和水平框行人检测结果的框表示不同，使用另一套评估器前需要先核对并转换格式。

## 成对图像推理

### 对两个图像目录推理

```bash
CUDA_VISIBLE_DEVICES=0 python tools/multi_infer_paired_DAOD.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --infer_vis_dir=/path/to/val/valimg \
  --infer_ir_dir=/path/to/val/valimgr \
  --output_dir=outputs/paired_predictions \
  --draw_threshold=0.2 \
  -o weights=/path/to/best_model.pdema
```

### 对单个图像对推理

```bash
CUDA_VISIBLE_DEVICES=0 python tools/multi_infer_paired_DAOD.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --infer_vis_img=/path/to/visible/00001.jpg \
  --infer_ir_img=/path/to/infrared/00001.jpg \
  --output_dir=outputs/one_pair \
  -o weights=/path/to/best_model.pdema
```

当前 OBB 脚本按照 DroneVehicle 数字文件名排序。请保持两个模态图像成对；自定义命名时调整排序规则。`draw_threshold` 只控制可视化框的显示，不是训练阶段 PLF 的筛选阈值。

## FLIR、CVC-14 与 KAIST

这三个数据集使用 [HBB 实现](DA-DPDETR-Prominent_Position_Shift-notheta/README.md)，采用水平框数据流程。

### 数据集切换

HBB 的 [`coco_detection_kaist_paired.yml`](DA-DPDETR-Prominent_Position_Shift-notheta/configs/datasets/coco_detection_kaist_paired.yml) 包含多个数据集块。启用一个数据块时，同时修改类别数、图像路径、训练标注和评估标注。

| 数据集 | 主要路径 |
| --- | --- |
| FLIR | `FLIR-image/{vi-train,ir-train,vi-test,ir-test}/`、`train_ir.json`、`val_ir.json` |
| CVC-14 | `train_DeformCAT/{vis,ir}/images/`、`val_DeformCAT/{vis,ir}/images/`、成对 COCO JSON |
| KAIST | `train_imgs/{vis,ir}/`、`val_imgs/{vis,ir}/`、`coco_annotations/` |

当前启用的是 CVC-14 数据块。它通过交换数据流名称使用 VIS 标注训练：训练配置的 `ir_*` 指向物理 VIS，`vis_*` 指向物理 IR。应独立核对每个输出及评估标注对应的真实模态。

在 HBB 项目目录中，主训练入口名称相同：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train_DAOD_no_flip_supression.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --eval
```

HBB 共用主配置不等于三个数据集各自的精确论文训练配置，需要针对实验设置数据集、训练阶段和测试协议。

### 行人检测 MR 评估

使用完整 GitHub 仓库中的[行人评估脚本](evaluation_script/evaluation_script.py)。下列命令从**仓库根目录**执行：

```bash
python evaluation_script/eval_cvc14.py \
  --gt evaluation_script/CVC-14_val_ir_coco_paired.json \
  --result /path/to/ir_bbox.json
```

CVC-14 评估器支持 `--day-list`、`--night-list`、`--min-height` 以及显式图像尺寸参数，适配其他结果格式时先查看 `--help`。

```bash
python evaluation_script/evaluation_script.py \
  --annFile evaluation_script/KAIST_annotation_Liu.json \
  --rstFiles /path/to/kaist_bbox.json
```

对比结果时统一真实模态、图像 ID、输出尺度、忽略框及测试子集规则。检测器默认的 COCO AP 不能直接替代行人结果表中的 MR⁻²。

## 论文报告结果

以下是论文报告值，不是本次文档或代码同步重新测得的结果。单位均为百分比。

| 数据集 | 训练标注 | 指标 | IR | VIS |
| --- | --- | --- | ---: | ---: |
| DroneVehicle | IR | mAP50 ↑ | 80.41 | 78.87 |
| DroneVehicle | VIS | mAP50 ↑ | 77.96 | 78.19 |
| FLIR | IR | mAP50 ↑ | 85.2 | — |
| FLIR | IR | mAP75 ↑ | 44.5 | — |
| FLIR | IR | mAP50:95 ↑ | 46.8 | — |
| CVC-14 | VIS | MR⁻² ↓ | 23.1 | 12.3 |
| KAIST | IR | MR⁻² ↓ | 23.92 | — |

[其他对比结果](https://drive.google.com/file/d/1R-X_KsVxttoID0Q0HnCcBpNNUwb8-tDi/view?usp=drive_link)

## 复现说明

当前工作代码不应直接视为论文训练实验的精确历史快照。

| DroneVehicle 训练部分 | 论文轮数 | 当前轮数 |
| --- | ---: | ---: |
| 标注模态预热 K1 | 20 | 5 |
| 单模态教师—学生学习 K2 | 10 | 10 |
| 单模态指导双模态 K3 | 15 | 20 |
| 双模态自提升 K4 | 20 | 65 |
| 总计 | 65 | 100 |

论文的阶段长度对应以下零起始边界：

```yaml
semi_start_epochs: 20
stage2_start_epochs: 30
stage3_start_epochs: 45
epoch: 65
```

这只是把论文轮数换算为配置边界，不是另行验证过的复现配置。只更改这四个值，不能同时解决实现流程层面的差异。

<details>
<summary>精确复现时需要核对的实现细节</summary>

- 当前训练器在 Stage 1 半监督部分已经调用完整标签对处理；论文在 Stage 2、Stage 3 引入完整 PLA。
- 标签集合的未匹配项补齐时点由 `semi_start_epochs + 4` 控制，没有直接绑定 Stage 2 边界。
- 当前 `linear` 无监督权重可能先超过 1，再回到 1，不是严格的 0 到 1 线性增长。
- PLF 用分数高于 0.2 的教师预测计算统计量，标准差采用所装 Paddle 的默认行为；最终筛选没有把 0.2 作为硬下限。
- SDLM 搜索尺度目前写死为 1.0，形状 IoU 接受阈值默认为 0.7；匹配循环未显式加入类别一致性条件。
- 成功匹配后的 VIS 监督采用教师预测中心，宽、高、角度来自 IR 真实框。
- `psudo_label_threhold: 0.6` 是历史配置字段，不是当前固定筛选阈值；`train_cfg` 的若干蒸馏字段也没有被实际损失路径使用。
- 基准数据流程读取双模态 JSON，并依据成对多边形几何过滤标注；建立完全不依赖另一模态标注文件的训练流程时，应处理这项接口约束。

</details>

开展对比实验时，记录实际配置、初始化权重、学生／教师身份、随机种子、训练预算、数据版本及测试协议，并区分最佳检查点和最终检查点。

## 常见问题

| 现象或问题 | 检查内容 |
| --- | --- |
| `ModuleNotFoundError: paddle` | 在运行脚本的同一 Python 环境中安装 PaddlePaddle。 |
| `ModuleNotFoundError: ext_op` | 在当前环境中编译 `ppdet/ext_op`。 |
| CUDA／算子 ABI 不兼容 | 针对当前 Python、Paddle、CUDA 组合重新编译。 |
| GPU 编号越界 | `device` 是可见设备中的逻辑编号，先使用 `CUDA_VISIBLE_DEVICES=0` 和 `gpu:0`。 |
| 导入了另一套 `ppdet` | 从正确项目目录运行，并检查 `ppdet.__file__`。 |
| 实际加载图像少于 JSON 数量 | 读取器可能过滤空样本或无效样本。 |
| 数据文件找不到 | 更新相关数据集根目录，并核对图像文件名、配对关系及图像 ID。 |
| 文件名排序时报整数转换错误 | 调整推理脚本的文件名排序规则。 |
| 选择 `.pdema` 仍提示检查点不存在 | 当前加载器还检查同前缀 `.pdparams` 文件，保留两者。 |
| VIS 评估异常 | 同时核对模型输出和 GT 模态；只更改 GT 文件不足以切换输出。 |
| 改 YAML 的 `0.6` 不影响伪标签数量 | 当前为批次自适应筛选，检查训练器中的 PLF 实现。 |
| Git 仓库里为什么没有权重 | 大型权重、训练输出和数据集在源代码版本控制之外管理。 |

## 引用与致谢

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

感谢 [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection)、[DPDETR](https://github.com/gjj45/DPDETR)、[RT-DETR](https://github.com/lyuwenyu/RT-DETR) 和 [DINO](https://github.com/IDEA-Research/DINO)。源文件保留上游署名与许可证声明。
