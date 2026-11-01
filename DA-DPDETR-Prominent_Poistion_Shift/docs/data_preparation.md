# Data Preparation

[Project home](../README.md) · [中文](data_preparation_zh.md)

## Data preparation

### Downloads

These are the dataset and initialization-weight links already provided by the project:

| Dataset | Download | Training label modality in the reported experiment |
| --- | --- | --- |
| DroneVehicle | [Google Drive](https://drive.google.com/file/d/1GLwW93BTqaaB_IJ96X_3oNO0RJgfqdR-/view?usp=drive_link) | IR or VIS |
| FLIR | [Google Drive](https://drive.google.com/file/d/1oZM_92-AYNflklvFlTUJUqUAAzBPX96f/view?usp=drive_link) | IR |
| CVC-14 | [Google Drive](https://drive.google.com/file/d/1Lcfm-baMqW2A3pYgCogBgWv0eXwnXUaJ/view?usp=drive_link) | VIS |
| KAIST | [Google Drive](https://drive.google.com/file/d/1vI82_bOGS82vvtn9zroNs6v7yGfg18nY/view?usp=drive_link) | IR |

Initialization weights: [ResNet-50](https://drive.google.com/file/d/1fvGWHRctR8q1LOrjQppp564xCmUw9qjz/view?usp=drive_link) · [RT-DETR](https://drive.google.com/file/d/1_evLYQ8OSCDbBOTDcalUNzVRixSAVEZ1/view?usp=drive_link).

Initialization weights do not contain a fully trained DOD-SA detector. Large checkpoints and datasets are excluded from Git tracking.

### DroneVehicle directory layout

```text
rbox_Drone_Vehicle/
├── train/
│   ├── trainimg/                       # VIS images
│   └── trainimgr/                      # IR images
├── val/
│   ├── valimg/                         # VIS images
│   └── valimgr/                        # IR images
├── train_vis_segmentation_paired.json
├── train_ir_segmentation_paired.json
├── val_vis_segmentation_paired.json
├── val_ir_segmentation_paired.json
└── label_list.txt
```

Configure [`configs/datasets/rbox_detection_drone-vechal_paired.yml`](../configs/datasets/rbox_detection_drone-vechal_paired.yml). Update `dataset_dir` in **TrainDataset, EvalDataset, EvalDataset2, and TestDataset**, as applicable, and verify the filenames against the downloaded files. The checked-in absolute dataset paths are examples from the development environment.

The paper's processed split contains 17,990 training pairs and 1,469 test pairs. The default reader filters empty samples, so the number of loaded records can be smaller than the JSON image count.

### Annotation format

The OBB reader uses COCO-style JSON with quadrilateral polygons. A minimal illustrative annotation is:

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

`bbox` is COCO `[x, y, width, height]`; `segmentation` stores the oriented quadrilateral. The example shows one category only; the real DroneVehicle configuration uses five. Preserve the provided category IDs and paired object ordering across the IR/VIS JSON files. Internal rotated-box angles are in radians and follow the code's OpenCV-style conversion.

The current benchmark loader expects both modality JSON files and paired polygons. Its preprocessing includes paired geometry checks. The conceptual single-modality annotation setting and this benchmark file interface should not be conflated; deleting the VIS JSON is not currently a supported way to run IR-only supervision.

### Modality roles

In the default OBB configuration, `ir_*` is the labeled physical IR stream and `vis_*` is the physical VIS stream. A VIS-supervised experiment requires consistently swapping image directories and annotation roles in all relevant dataset blocks. Changing only the evaluation annotation path does not change which model output is produced.
