# π 子棋（可变棋盘）

棋盘边长可选 4 到 25，所有尺寸共用一份策略和价值网络。6路及以下和棋，7路难度较高，8路及以上先胜。此目录有自己的构建脚本、启动脚本和训练配置。[原版 π 子棋规则](../README.md)

## 对弈与分析

在 Windows 上准备 Python 3.11 或更新版本，以及 Visual Studio x64 C++ 工具。在仓库根目录运行以下命令。

```powershell
cd variable-board
powershell -NoProfile -ExecutionPolicy Bypass -File .\c\build.ps1
python .\python\pichess_gui.py --board-size 13
```

对弈窗口可以切换边长，切换时开始新一局。双人模式使用 Python 自带的 Tkinter。人机对弈和局面分析还需 PyTorch 和 NumPy。加载 ONNX 时需 ONNX Runtime，加载 TensorRT 引擎时需 NVIDIA CUDA GPU 和 TensorRT 10。

GUI 根据训练配置的输出目录寻找最近完成的模型，也可以用 `--run-dir` 指定目录。自动模式优先加载与当前棋盘匹配的 ONNX 或 TensorRT 文件，缺少对应文件时用同一份 PyTorch 权重。手动加载的 ONNX 或 TensorRT 文件应与当前棋盘边长一致。

使用 CUDA PyTorch 时，对弈和局面分析会提前批量评估候选叶子。原搜索选中某个叶子后才使用缓存的评估结果，访问次数和价值按实际选中的路径回传。加载重新编译的规则与搜索 DLL 后即可使用此功能。

## 自对弈与训练

在支持 CUDA 的 NVIDIA GPU 上安装 CUDA 版 PyTorch。默认自对弈使用 TensorRT。引擎不可用时回退到 PyTorch CUDA FP16。每局按搜索次序逐个评估并回传叶子，多局的待评估叶子合成一个推理批次。以下命令从 `variable-board/` 运行。

```powershell
python -m pip install "numpy>=1.26"
.\train.cmd --show-config
.\train.cmd --board-sizes "4,9,13" --rounds 1
.\train-gui.cmd
```

默认按历代自对弈累计的深搜局面数平衡尺寸，训练滑窗独立设置。默认对 7×7、8×8 和 9×9 分别使用 5、3 和 2 的相对权重，其余尺寸权重为 1。一代可以只跑部分尺寸。调度器优先补绝对局面欠额最大的尺寸，从已发布代的统计快照和当前代已保存的棋谱恢复。

可在 `training.toml` 或训练窗口按边长列表的顺序设置相对权重，留空表示等权。命令行用 `--board-sizes` 覆盖边长列表，搭配 `--board-size-weights` 指定权重。显式设置 `--games` 时切换到按开局数控制的模式，各尺寸按权重抽取。

同一尺寸连续开多批对局，空槽优先补局。调度器用实际每局样本数和耗时估算本组局数，默认按并行槽位的 6 到 16 倍排队，在代末计入在途样本并停止补局。每批完成的棋谱在内存中压缩成一个 `wave-*.zip`，保存后继续当前组。GUI 日志显示各组的每局深搜局面数、每分钟产出和平均推理批量。

局面目标和开局上限均为 0 时，每代的深搜局面软目标为 `8 × 并行槽位设置 × 尺寸种数`。默认配置约为 45,056 个，达到目标后收完已开局。也可用 `--positions` 指定目标。回放滑窗默认为 1,000,000 个局面，每代训练 2 轮。大棋盘按格数调整批量，训练时累计梯度到配置的训练批量左右再更新权重。

默认模型为 4 层、128 通道，每层使用全局注意力。每格输入先拼接以棋盘中心为原点的 x、y，再拼接到左、右、上、下边缘的格距。两类坐标每格步长均为 1，边缘格距从 0 起算，偶数边长的中央坐标为 −0.5 和 +0.5。这样做是为了给共享模型直接提供跨尺寸一致的中心参照，同时保留到各方向边缘的距离。其对完整模型棋力的影响有待训练验证。根节点噪声总浓度为 `0.03 × 边长²`，噪声混合比例为 `0.25`。

训练结果默认写入 `variable-board/runs/variable`。每代保存一份 `model.pt`，供所有边长自对弈和人机对弈。需要 ONNX 文件时，可在对弈窗口按当前边长导出。可以在训练窗口点「仅训练一代」，或通过 `.\train.cmd --train-only` 从现有回放继续训练。

PyTorch 后端在内存中复用常见批量的 CUDA Graph。要使用 TensorRT，安装根目录 `requirements.txt` 中对应的依赖，在训练窗口的「运行与推理」里选 `tensorrt`，或传 `--selfplay-backend tensorrt`。该模式在某份权重第一次用于某个边长的自对弈时编译，对应文件保存在该代的 `size-<边长>/v<模型版本>/` 目录。两个后端可以在暂停后切换。

第 11 版在自对弈和对局搜索中使用模型预测的不确定度为价值回传加权。冷启动时使用单位权重，训练过短期价值和误差预测后即使用模型权重。自对弈会为保存的每个训练局面生成短期价值标签，训练要求每份棋谱归档都包含该标签。更新后用 `c/build.ps1` 重编搜索 DLL。

规则测试和一个较小的训练试跑命令如下。

```powershell
python -m unittest discover -s python -p "test_*.py"
.\train.cmd --run-dir runs/smoke --rounds 1 --board-sizes "4,9" --positions 200 --replay-positions 500 --parallel 16 --shallow 16 --deep 48 --batch-size 64
```
