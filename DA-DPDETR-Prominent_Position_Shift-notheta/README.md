# DOD-SA · FLIR / CVC-14 / KAIST (HBB)

[Repository guide](https://github.com/Hang-J/DOD-SA#readme) · [中文说明](https://github.com/Hang-J/DOD-SA/blob/main/README_zh.md)

This is the horizontal-box implementation. Run commands from this directory, which directly contains `configs`, `ppdet`, and `tools`.

## Setup and dataset selection

Install a CUDA-compatible PaddlePaddle package and run `python -m pip install -r requirements.txt`. The source layout is independent of the DroneVehicle OBB implementation.

Edit [`configs/datasets/coco_detection_kaist_paired.yml`](configs/datasets/coco_detection_kaist_paired.yml). Enable one dataset block and set its paths, class count, training annotations, and evaluation annotations. The checked-in active block is **CVC-14**. It swaps the stream names so the `ir_*` training fields refer to the labeled VIS modality and the `vis_*` fields refer to IR. Check the physical evaluation modality separately when selecting `EvalDataset.anno_path`.

Expected dataset layouts:

```text
KAIST:  train_imgs/{vis,ir}/, val_imgs/{vis,ir}/, coco_annotations/
FLIR:   FLIR-image/{vi-train,ir-train,vi-test,ir-test}/, train_ir.json, val_ir.json
CVC-14: train_DeformCAT/{vis,ir}/images/, val_DeformCAT/{vis,ir}/images/,
        train_{vis,ir}_coco_paired.json, val_{vis,ir}_coco_paired.json
```

The main config is `configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml`; runtime settings are in `configs/runtime_kaist.yml`. The shared main config is a working configuration, not separate exact paper recipes for all three datasets.

## Train, evaluate, infer

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train_DAOD_no_flip_supression.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --eval
```

```bash
CUDA_VISIBLE_DEVICES=0 python tools/eval_multi_DAOD.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  -o weights=/path/to/checkpoint.pdema
```

```bash
CUDA_VISIBLE_DEVICES=0 python tools/multi_infer_paired_DAOD.py \
  -c configs/DA-DPDETR/damsdet_r_paired_DAOD_r50vd_6x.yml \
  --infer_vis_dir=/path/to/visible_images \
  --infer_ir_dir=/path/to/infrared_images \
  --output_dir=outputs/paired_predictions \
  -o weights=/path/to/checkpoint.pdema
```

The entry points default to logical `gpu:0`; override with `-o device=gpu:1` if needed. Keep VIS and IR images paired and adapt the script's filename sorting to the chosen dataset. Check the checkpoint's student/EMA identity before reporting results.

## Pedestrian metrics

The detector's default COCO evaluator reports AP. The paper's KAIST and CVC-14 tables use MR⁻², calculated with the scripts in [`evaluation_script`](../evaluation_script). Run their `--help` commands from the repository root and select the correct modality and subset protocol.

Dataset / initialization-weight links, reported results, and citation information are in the repository guide.
