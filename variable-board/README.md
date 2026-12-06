# π 子棋（可变棋盘）

暂未验证，主要是训练效率有待优化（编译 22 种 TRT 引擎/直接用 CUDA 运行 22 种局面的效率尚未对比，如何分配自对弈局数有待优化，以及其它可能存在的小问题）。棋盘边长可选 4 到 25，沿用[原版 π 子棋规则](../README.md)。此目录有自己的构建脚本、启动脚本和训练配置。

## 对弈与分析

在 Windows 上准备 Python 3.11 或更新版本，以及 Visual Studio x64 C++ 工具。在仓库根目录运行以下命令。

```powershell
cd variable-board
powershell -NoProfile -ExecutionPolicy Bypass -File .\c\build.ps1
python .\python\pichess_gui.py --board-size 13
```

对弈窗口可以切换边长，切换时开始新一局。双人模式使用 Python 自带的 Tkinter。人机对弈和局面分析还需 PyTorch 和 NumPy。加载 ONNX 时需 ONNX Runtime，加载 TensorRT 引擎时需 NVIDIA CUDA GPU 和 TensorRT 10。

GUI 根据训练配置的输出目录寻找最近完成的模型，也可以用 `--run-dir` 指定目录。自动模式优先加载与当前棋盘匹配的 ONNX 或 TensorRT 文件，缺少对应文件时用同一份 PyTorch 权重。手动加载的 ONNX 或 TensorRT 文件应与当前棋盘边长一致。

## 自对弈与训练

在支持 CUDA 的 NVIDIA GPU 上安装 CUDA 版 PyTorch。默认自对弈使用 PyTorch CUDA FP16 直接加载检查点。以下命令从 `variable-board/` 运行。

```powershell
python -m pip install "numpy>=1.26"
.\train.cmd --show-config
.\train.cmd --board-sizes "4,9,13" --rounds 1
.\train-gui.cmd
```

默认在 4 到 25 的所有整数边长上做自对弈。每局独立抽样，9×9 占 25%，其余 21 种边长等分 75%，每种约占 3.57%。这些是开局概率，各尺寸产生的深搜局面占比还取决于棋局长度。

可在 `training.toml` 或训练窗口按边长列表的顺序设置相对权重。权重留空时等概率抽取。命令行用 `--board-sizes` 覆盖边长列表，搭配 `--board-size-weights` 可为新列表指定权重。

调度器提前给多个对局编号分配边长，再按尺寸聚合推理。待排队的编号还未开局。每个尺寸留出少量待开对局，已结束的槽位可以补开。续训时同一代的同一对局编号会得到相同边长。每批棋谱、统计和训练样本在内存中压缩成一个 `wave-*.zip` 后写入，其中记录棋盘边长。训练按尺寸组批，所有尺寸更新同一份权重。

训练默认每代收集 50,000 个深搜局面，回放滑窗为 400,000 个局面，模型为 4 层、128 通道，每代训练 3 轮。尺寸超过 9 时，按注意力矩阵大小缩小每批的并行对局数、推理批量和训练批量。根节点噪声总浓度为 `0.03 × 边长²`，噪声混合比例为 `0.25`。

训练结果默认写入 `variable-board/runs/variable`。每代保存一份 `model.pt`，供所有边长自对弈和人机对弈。需要 ONNX 文件时，可在对弈窗口按当前边长导出。可以在训练窗口点「仅训练一代」，或通过 `.\train.cmd --train-only` 从现有回放继续训练。

如需使用 TensorRT，安装根目录 `requirements.txt` 中对应的依赖，再在训练窗口的「运行与推理」里选 `tensorrt`，也可传 `--selfplay-backend tensorrt`。该模式按尺寸生成 ONNX 和 TensorRT 文件，保存在该代的 `size-<边长>/` 目录。两个后端可以在暂停后切换。

规则测试和一个较小的训练试跑命令如下。

```powershell
python -m unittest discover -s python -p "test_*.py"
.\train.cmd --run-dir runs/smoke --rounds 1 --board-sizes "4,9" --positions 200 --replay-positions 500 --parallel 16 --shallow 16 --deep 48 --batch-size 64
```
