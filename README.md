# π 子棋（原版规则）

可变棋盘版位于 `variable-board` 分支，支持选择 4×4 至 25×25 的棋盘，代码和训练配置放在同名子目录。[可变棋盘版说明](https://github.com/liemark/pi-chess-ai/tree/variable-board/variable-board)

在 9×9 棋盘上下棋，黑方先行，双方交替行动。每手可以在空位落一颗整子或一片库存中的碎片，也可以切割棋盘上任一颜色的整子。整子无限供应，开局双方没有碎片。碎片落下后消耗一个库存，盘上的碎片不能再切。

整子的重量为 1，小片为 π−3，大片为 4−π。切割时选一片留在原位，另一片回到原棋颜色的库存。横、竖、两种斜线中，任一条同色连续线从头到尾恰好重 π 时，该颜色获胜。整条线超过 π 时，即使其中一段正好为 π，也不判胜。棋盘填满且无整子可以切割时为和棋。

例如，四颗连续整子切一颗留小片，变成三整子加一小片即可获胜。两小片、一大片和两整子组成的连续线同样恰好为 π。

## 启动

在 Windows 的项目目录下运行。首次编译需要 Visual Studio 的 x64 C++ 工具。双人模式使用 Python 3.11 或更高版本自带的 Tkinter。CPU 人机对弈使用 PyTorch 和 NumPy，加载 ONNX 模型还需 ONNX Runtime。TensorRT 自对弈需要支持 CUDA 的 NVIDIA GPU、CUDA 版 PyTorch、TensorRT 10 和 ONNX。项目依赖列在 `requirements.txt`。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\c\build.ps1
python .\python\pichess_gui.py
```

在安装了 PyTorch 和 NumPy 的 Python 环境中，可以直接启动人机模式。

```powershell
python .\python\pichess_gui.py --mode black
```

右侧选择双人对弈、人机执黑或人机执白。点击空交叉点落子，点击任一整子打开切割菜单。落碎片前先在右侧选择小片或大片。

人机和局面分析自动选用 `runs/pi` 中最新完成的训练代，依次尝试 CPU ONNX、TensorRT 和 PyTorch。没有已训练模型时会使用随机初始化网络。通过「模型 → 加载模型」可选择 `.onnx`、`.plan`、`.pt` 或 `.pth`，也可用「使用最新一代」恢复自动加载。

点击「分析局面」后，棋盘用「整／小／大」标出落子候选，用棋子下方的「留小／留大」标出切割候选。同一格可同时标出多个动作，红字代表 MCTS 推荐。鼠标移到交叉点，右侧会逐行显示该格每个合法动作的估计胜率和访问次数。右键可锁定或解锁，切换「全部候选」可查看全局排行。零次访问的动作暂时没有胜率估计。和棋按半胜计入估计胜率。

分析中的「证胜·N」「证负·N」「证和」来自规则终局和搜索树中的胜负证明。N 是这条证明中的半回合数（双方每次动作各算一手）。已经证明获胜的走法优先于估计胜率和访问次数。根局面一旦证明，搜索可提前结束。

「思考设置」可分别修改人机每手、分析每手的 MCTS 模拟次数，初始均为 200。也可以选择最新模型的后端和 CPU ONNX 线程数，初始为 2 线程。显式加载模型文件时按文件格式使用对应后端。启动参数包括 `--model`、`--simulations`、`--analysis-simulations`、`--backend`、`--onnx-threads` 和 `--random`。

每个完成训练代已含 `model.onnx`。其他 pi 子棋权重可用「模型 → 导出 ONNX」或以下命令转换。导出会检查动态批量和三个输出与 PyTorch 的一致性，可在 CPU 上完成。

```powershell
python .\python\pichess_onnx.py .\runs\pi\gen-000004\model.pt --output .\pi-chess.onnx
```

## 自对弈训练

在训练用的 Python 环境中安装 CUDA 版 PyTorch，再安装项目依赖。

```powershell
python -m pip install -r requirements.txt
```

双击 `train-gui.cmd` 打开独立训练窗口。点击「开始训练」运行自对弈和训练闭环。用「另存配置」和「打开配置」管理配置，用「保存为默认」更新项目的 `training.toml`。停止后可用相同设置继续已保存的批次。

「仅训练一代（跳过自对弈）」用现有棋谱训练一次，使用同一窗口里设置的局面滑窗、训练轮数和批大小。当前暂停的下一代如有完整批次，也会纳入可选棋谱。新权重完成后发布为最新一代，供对弈和后续自对弈使用。有 CUDA 和 TensorRT 时也会编译引擎。命令行入口是 `train.cmd --train-only`。

「模型尺寸」可设层数、宽度、注意力头和残差流数，0 表示沿用最新一代。使用同尺寸时继续最新权重，如需在已有棋谱上更换模型尺寸，使用「仅训练一代」，从随机权重开始训练。模型检查点保存结构，加载旧检查点时可从权重恢复尺寸。

训练窗口右侧的「损失曲线」实时显示本轮累计平均损失，可切换总损失、策略、软策略、价值，横轴为训练步。每代目录中的 `loss.jsonl` 保留曲线采样，`metrics.json` 保留完整每轮汇总。用「加载最近一代」可查看历史曲线。

也可以运行 `train.cmd` 按默认配置开始。启动脚本使用当前环境的 `python`，也可以通过 `PI_CHESS_PYTHON` 指定解释器。命令行参数覆盖 TOML 中同名设置，训练默认写入项目下的 `runs/pi`。

```powershell
.\train.cmd --show-config
.\train.cmd --config custom.toml --rounds 1
```

流水线先编译随机权重的引擎，再用上一代引擎批量自对弈、保存棋谱和深搜样本、从旧权重继续训练、导出 ONNX 并编译下一代引擎。编译后会核对 TensorRT 与 PyTorch 的三个输出。每代完成后模型会被对弈 GUI 自动发现。持续训练可将 `rounds` 设为 0。

默认每新增 50,000 个深搜局面训练一代，回放滑窗精确取最近 400,000 个局面，数据较少时用现有样本。预算按已结束对局累计，达到目标后停止补开，已开局的对局继续下完，因此本代实收样本可能高于目标。可另设 `games` 作为开局上限。默认 200／1000 次搜索等概率选择，只有深搜局面用于训练。每代训练 3 轮，批大小 1024、学习率 `3e-4`、权重衰减 `1e-4`，策略／软策略／价值损失权重为 1／8／1。

各活跃局的待评估叶节点一起发给 TensorRT，终局由规则引擎直接估值。已完成的棋谱在后台分批保存。每代的 `inference.json` 记录实际推理批量和补位次数。

快速试跑可以缩小局数和搜索预算。

```powershell
.\train.cmd --run-dir runs/smoke --rounds 2 --positions 300 --replay-positions 1000 --parallel 24 --shallow 24 --deep 96 --batch-size 128
```

每代目录含 `model.pt`、`model.onnx`、`model.plan` 和 `metrics.json`。每批自对弈保存为一个 `wave-*.zip`。归档包含逐局记录 `games.jsonl`、批次统计 `stats.json`，以及深搜局面、稀疏策略和终局价值标签的 NumPy 数组。归档在内存压缩完成后一次写入。

## 网络

沿用 Popucom Chess 的 PoPE／AttnRes Transformer 主干，默认使用 4 层、128 通道、4 个注意力头。输入从行棋方视角编码。前六个平面按己方整子、小片、大片，对方整子、小片、大片排列。后四个平面是己方小片、大片和对方小片、大片的库存，按棋盘面积归一化。内部坐标编码照旧。

`policy` 和 `softpolicy` 各输出 405 个 logits。它们按落整子、落小片、落大片、切割留小片、切割留大片分成五个 9×9 平面。`value` 是当前行棋方的胜负价值，范围为 −1 到 1。

## 运行规则测试

```powershell
python -m unittest discover -s python -p "test_*.py"
```

## 测速

有本机生成的引擎和棋谱后，可以测 MCTS 与 TensorRT 吞吐。以下命令使用上面的试跑目录。

```powershell
python -m pip install psutil nvidia-ml-py
python .\python\benchmark_slots.py .\runs\smoke\gen-000001\model.plan --samples .\runs\smoke\gen-000001 --slots 64 128 256
```

模型主干源自采用 MIT 许可的 Popucom Chess 参考实现。[参考项目](https://github.com/liemark/popucom_chess_c-python) · [LICENSE](LICENSE)
