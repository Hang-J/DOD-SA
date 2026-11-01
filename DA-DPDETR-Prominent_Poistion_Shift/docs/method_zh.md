# 方法与代码结构

[返回项目首页](../README_zh.md) · [English](method.md)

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

主要模型为 [`DAMSDET_Rotate_Paired_DAOD`](../ppdet/modeling/architectures/damsdet_rotate.py)。`infer_paired` 前向路径使用 DMD-Branch；模型对象仍包含训练模块，统计参数量时应明确采用的口径。

### 渐进式训练

论文描述的训练流程分为三个阶段：

```mermaid
flowchart LR
    A["Stage 1：单模态分支训练"] --> B["Stage 2：单模态指导双模态分支"]
    B --> C["Stage 3：双模态分支自提升"]
    C --> D["推理：分别输出 IR 与 VIS 框"]
```

Stage 1 包含标注模态的纯监督预热，以及单模态教师—学生学习；Stage 2 引入双模态解耦检测分支，同时保留单模态监督；Stage 3 使用双模态教师指导双模态学生进一步优化。

当前工作实现和论文的精确训练设置需要区分，详见[复现说明](technical_reference_zh.md#复现说明)。

### 伪标签分配

PLA 由三个组件组成：

1. **PLF：伪标签筛选。** 根据批次内教师检测置信度的统计量确定自适应阈值。
2. **SDLM：形状感知的双模态标签匹配。** 在标注框附近搜索候选，并依据形状相似性建立对应。
3. **DLC：动态标签校正。** 维护历史标签对，在当前预测缺失时保留已有监督。

当前 OBB 匹配实现先对齐候选框中心以计算 IoU，再在局部搜索区域中进行贪心一对一匹配；历史标签对保存在 `vis_gt_data`。具体逻辑见 [`paired_label_processing()`](../ppdet/engine/trainer_DAOD_no_flip_supression.py)。

## 版本选择与代码结构

| 实现 | 数据集 | 边界框形式 | 说明 |
| --- | --- | --- | --- |
| OBB | DroneVehicle | 旋转框／四边形 | 本文档的主要训练与推理命令 |
| HBB | FLIR、CVC-14、KAIST | 水平框 | [HBB 使用说明](https://github.com/Hang-J/DOD-SA/blob/main/DA-DPDETR-Prominent_Position_Shift-notheta/README.md) |

GitHub 仓库保留原目录名 `DA-DPDETR-Prominent_Poistion_Shift` 和 `DA-DPDETR-Prominent_Position_Shift-notheta`。它们是两个独立 Python 项目，每个目录下直接包含代码，没有额外的 `DA-DPDETR/` 层级。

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

OBB 版本的主要文件：

| 文件 | 作用 |
| --- | --- |
| [`tools/train_DAOD_no_flip_supression.py`](../tools/train_DAOD_no_flip_supression.py) | 主训练与续训入口 |
| [`tools/eval_multi_DAOD.py`](../tools/eval_multi_DAOD.py) | 独立 IR 评估入口 |
| [`tools/multi_infer_paired_DAOD.py`](../tools/multi_infer_paired_DAOD.py) | 成对图像推理与可视化 |
| [`ppdet/engine/trainer_DAOD_no_flip_supression.py`](../ppdet/engine/trainer_DAOD_no_flip_supression.py) | 阶段切换、教师预测、PLA 与优化 |
| [`ppdet/modeling/architectures/damsdet_rotate.py`](../ppdet/modeling/architectures/damsdet_rotate.py) | 单模态及双模态前向路径 |
| [`ppdet/modeling/transformers/dpdetr_transformer.py`](../ppdet/modeling/transformers/dpdetr_transformer.py) | 单模态及解耦双模态解码器 |
| [`ppdet/modeling/losses/detr_loss.py`](../ppdet/modeling/losses/detr_loss.py) | 分类、边界框与角度损失 |
| [`ppdet/optimizer/ema.py`](../ppdet/optimizer/ema.py) | 教师权重的指数移动平均 |

当前版本以上述三个命令行入口为准。通用训练／导出脚本和旧实验训练器是历史文件，不能直接替代当前分阶段训练器。
