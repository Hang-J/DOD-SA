# DOD-SA · DroneVehicle 旋转框版本

[论文](https://arxiv.org/abs/2508.10445) · [仓库完整说明](https://github.com/Hang-J/DOD-SA/blob/main/README_zh.md) · [English](README.md)

本目录包含 DroneVehicle 上的 DOD-SA 旋转框实现。请在包含 `configs`、`ppdet`、`tools` 的当前目录运行命令。

## 安装与数据

本次导入、配置及主要入口检查使用 Python 3.8.20、PaddlePaddle GPU 2.5.2、NumPy 1.23.5、OpenCV 4.6.0.66。

安装匹配本机 CUDA 的 PaddlePaddle 后执行：

```bash
python -m pip install -r requirements.txt
```

旋转框算子编译见 [`ppdet/ext_op/README.md`](ppdet/ext_op/README.md)。数据组织见 [English 数据说明](README.md#dataset)，在 [`configs/datasets/rbox_detection_drone-vechal_paired.yml`](configs/datasets/rbox_detection_drone-vechal_paired.yml) 中修改路径。

数据集和初始化权重的下载地址见仓库完整说明。ResNet／RT-DETR 初始化权重不能作为完整训练后的 DOD-SA 权重使用。

## 训练、评估和推理

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train_DAOD_no_flip_supression.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --eval
```

通过 `-o pretrain_weights=/path/to/backbone.pdparams` 指定本地初始化权重；通过 `-r /path/to/checkpoint` 续训。默认使用逻辑设备 `gpu:0`，可通过 `-o device=gpu:1` 覆盖。

当前保存逻辑中，`.pdema` 为 EMA 教师权重，`.pdparams` 为学生权重。独立评估显式指定对应文件：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/eval_multi_DAOD.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  -o weights=/path/to/best_model.pdema
```

该入口默认评估 IR，尚无 VIS 输出选择参数。VIS 指标应将成对预测中的 VIS 框与 VIS 真实标注配套计算，仅更换标注文件不会切换输出。

```bash
CUDA_VISIBLE_DEVICES=0 python tools/multi_infer_paired_DAOD.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --infer_vis_dir=/path/to/val/valimg \
  --infer_ir_dir=/path/to/val/valimgr \
  --output_dir=outputs/paired_predictions \
  -o weights=/path/to/best_model.pdema
```

图像按 DroneVehicle 数字文件名排序，自定义命名需要调整推理脚本中的排序规则。

## 配置与论文结果

当前工作配置为：ResNet-50-vd、3 个特征尺度、6 层解码器、8 个注意力头、300 个查询，batch size 为 4，AdamW 主学习率与权重衰减均为 `1e-4`，EMA 衰减为 `0.9999`。

当前半监督、Stage 2、Stage 3 的起始 epoch 索引分别为 `5 / 15 / 35`，总计 100 轮。论文的 DroneVehicle 设置 `20/10/15/20` 对应阶段边界 `20/30/45`、总计 65 轮。本次发布保留本地训练算法及超参数，不将当前默认配置描述为论文实验的精确复现配置。论文报告值见仓库完整说明。

主训练器和 PLA 位于 `ppdet/engine/trainer_DAOD_no_flip_supression.py`。旧通用训练／导出脚本是历史入口，当前版本以上述三个主入口为准。
