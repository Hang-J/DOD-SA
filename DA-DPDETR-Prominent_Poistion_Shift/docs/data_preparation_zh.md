# 数据准备

[返回项目首页](../README_zh.md) · [English](data_preparation.md)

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

编辑 [`configs/datasets/rbox_detection_drone-vechal_paired.yml`](../configs/datasets/rbox_detection_drone-vechal_paired.yml)，按实际使用情况更新 **TrainDataset、EvalDataset、EvalDataset2、TestDataset** 的 `dataset_dir`，同时核对图像子目录和 JSON 文件名。配置中的绝对数据路径来自开发环境，需要替换成自己的路径。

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
