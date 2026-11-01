# 训练、评估与推理

[返回项目首页](../README_zh.md) · [English](usage.md)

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

这三个数据集使用 [HBB 实现](https://github.com/Hang-J/DOD-SA/blob/main/DA-DPDETR-Prominent_Position_Shift-notheta/README.md)，采用水平框数据流程。

### 数据集切换

HBB 的 [`coco_detection_kaist_paired.yml`](https://github.com/Hang-J/DOD-SA/blob/main/DA-DPDETR-Prominent_Position_Shift-notheta/configs/datasets/coco_detection_kaist_paired.yml) 包含多个数据集块。启用一个数据块时，同时修改类别数、图像路径、训练标注和评估标注。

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

使用完整 GitHub 仓库中的[行人评估脚本](https://github.com/Hang-J/DOD-SA/blob/main/evaluation_script/evaluation_script.py)。下列命令从**仓库根目录**执行：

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
