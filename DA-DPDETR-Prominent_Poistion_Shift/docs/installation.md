# Installation

[Project home](../README.md) · [中文](installation_zh.md)

## Environment and installation

### Reference environment

| Component | Version |
| --- | --- |
| Python | 3.8.20 |
| PaddlePaddle GPU | 2.5.2 |
| NumPy | 1.23.5 |
| OpenCV | 4.6.0.66 |

These versions were used for import, configuration and CLI checks. A complete training run, a fresh CUDA extension build, and checkpoint-resume equivalence were not revalidated by this documentation update.

### Install dependencies

```bash
git clone https://github.com/Hang-J/DOD-SA.git
cd DOD-SA/DA-DPDETR-Prominent_Poistion_Shift
```

If using a standalone local copy, open the directory that directly contains `configs`, `ppdet`, and `tools` instead.

Install a [PaddlePaddle build compatible with your CUDA environment](https://www.paddlepaddle.org.cn/install/quick), then install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

The dependency file is [`requirements.txt`](../requirements.txt). The scripts insert the local project into `sys.path`; editable package installation is not required for the commands in this guide.

### Build custom operators

Build the rotated-box operators in the active Python environment:

```bash
cd ppdet/ext_op
python setup.py install
cd ../..
```

Details: [rotated-box operator instructions](../ppdet/ext_op/README.md).

Source for the optional custom multi-scale deformable-attention operator is also included:

```bash
cd ppdet/modeling/transformers/ext_op
python setup_ms_deformable_attn_op.py install
cd ../../../..
```

See [deformable-attention instructions](../ppdet/modeling/transformers/ext_op/README.md) for operator checks. Compile against your own environment rather than copying another machine's `build/` or `.so` files.

### Check the installation

```bash
python -c "import paddle, ppdet; print(paddle.__version__); print(ppdet.__file__)"
python tools/train_DAOD_no_flip_supression.py --help
python tools/eval_multi_DAOD.py --help
python tools/multi_infer_paired_DAOD.py --help
```

The printed `ppdet` path should belong to the implementation you selected.
