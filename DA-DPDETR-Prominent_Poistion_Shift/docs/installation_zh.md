# 安装指南

[返回项目首页](../README_zh.md) · [English](installation.md)

## 安装与环境

### 参考环境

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

依赖文件为 [`requirements.txt`](../requirements.txt)。脚本会把当前项目加入 `sys.path`，直接运行本文命令不需要额外执行 `pip install -e .`。

### 编译自定义算子

在当前 Python 环境中编译旋转框相关算子：

```bash
cd ppdet/ext_op
python setup.py install
cd ../..
```

具体说明见[旋转框算子安装文档](../ppdet/ext_op/README.md)。

仓库还保留了可选的多尺度可变形注意力自定义算子源码：

```bash
cd ppdet/modeling/transformers/ext_op
python setup_ms_deformable_attn_op.py install
cd ../../../..
```

算子检查方式见[可变形注意力说明](../ppdet/modeling/transformers/ext_op/README.md)。请针对自己的环境编译，避免直接复用其他机器的 `build/` 或 `.so` 文件。

### 检查安装

```bash
python -c "import paddle, ppdet; print(paddle.__version__); print(ppdet.__file__)"
python tools/train_DAOD_no_flip_supression.py --help
python tools/eval_multi_DAOD.py --help
python tools/multi_infer_paired_DAOD.py --help
```

打印出的 `ppdet` 路径应指向当前选择的实现。
