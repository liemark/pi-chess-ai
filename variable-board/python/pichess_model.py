"""Policy/value network with the MIT-licensed Popucom Chess backbone."""

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from pichess_game import Action, DEFAULT_BOARD_SIZE, MAX_BOARD_SIZE, NUM_INPUT_CHANNELS, boards_to_tensor_data
from pichess_training_config import MODEL_DEFAULTS


RUN_DIR = Path(__file__).resolve().parents[1] / "runs" / "variable"
MODEL_VERSION = 6
NEIGHBORHOOD_WIDTH = 9
INPUT_NAME = "board"
OUTPUT_NAMES = ("policy", "softpolicy", "value")


MIN_WAVELENGTH = 2.0
# A quarter of the longest wavelength exceeds the largest axis span (24 squares).
MAX_WAVELENGTH = 128.0


class RMSNorm(nn.Module):
    """
    改用 RMSNorm。
    """

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x_f32 = x.float()
        res = x_f32 * torch.rsqrt(x_f32.pow(2).mean(-1, keepdim=True) + self.eps)
        return res.to(dtype) * self.weight


class PoPEPositionalManager(nn.Module):
    """
    Polar Coordinate Position Embedding (PoPE)
    解耦 What (Content) 和 Where (Position)
    对于明确已知边界的任务，不需要原论文中的可变参数 delta
    方便预计算缓存位置嵌入相位
    指定最大/最小波长，并保持对数分布
    """

    def __init__(self, dim, min_wl=MIN_WAVELENGTH, max_wl=MAX_WAVELENGTH):
        super().__init__()
        # dim 是 head_dim
        half_hd = dim // 2

        # 频率计算：
        # 波长 lambda = 2 * pi / freq
        # 令 lambda 在 [min_wl, max_wl] 之间成对数分布
        # log(lambda) = log(min_wl) + i * (log(max_wl) - log(min_wl)) / (half_hd - 1)
        # freq = 2 * pi / exp(log_lambda)

        if half_hd > 1:
            log_min_wl = math.log(min_wl)
            log_max_wl = math.log(max_wl)
            # 生成对数间隔的波长
            weights = torch.linspace(0, 1, steps=half_hd)
            log_wavelengths = log_min_wl + weights * (log_max_wl - log_min_wl)
            wavelengths = torch.exp(log_wavelengths)
            inv_freq = (2.0 * math.pi) / wavelengths
        else:
            inv_freq = torch.tensor([(2.0 * math.pi) / min_wl])

        # 缓存坐标网格 (N, N) -> (N*N, 1)
        coords = torch.arange(MAX_BOARD_SIZE, dtype=torch.float32)
        # indexing='ij' 保持 (y, x) 对应关系
        y_c, x_c = torch.meshgrid(coords, coords, indexing='ij')

        # 计算相位 phi = position * frequency
        # x 轴和 y 轴各占一半通道
        phi_x = x_c.unsqueeze(-1) * inv_freq
        phi_y = y_c.unsqueeze(-1) * inv_freq
        phi = torch.cat([phi_x, phi_y], dim=-1)
        self.register_buffer("cos_phi", phi.cos(), persistent=False)
        self.register_buffer("sin_phi", phi.sin(), persistent=False)

    def get_sincos(self, board_size):
        return (self.cos_phi[:board_size, :board_size].flatten(0, 1),
                self.sin_phi[:board_size, :board_size].flatten(0, 1))


class PoPE2DAttention(nn.Module):
    """
    Softplus 只是为了防止负数产生的 π 相位
    不如直接改用 TRT 高度优化的 ReLU
    """

    def __init__(self, dim, num_heads):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv_proj = nn.Linear(dim, dim * 3, bias=True)
        self.out_proj = nn.Linear(dim, dim, bias=True)
        self.pos_manager = PoPEPositionalManager(self.head_dim)

    def forward(self, x, board_size, mask=None):
        b, n, d = x.shape
        h, hd = self.num_heads, self.head_dim

        qkv = self.qkv_proj(x).view(b, n, 3, h, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # 极坐标旋转 (PoPE 核心)
        mu_q, mu_k = F.relu(q), F.relu(k)
        cos_p, sin_p = self.pos_manager.get_sincos(board_size)

        q_p = torch.cat([mu_q * cos_p, mu_q * sin_p], dim=-1)
        k_p = torch.cat([mu_k * cos_p, mu_k * sin_p], dim=-1)

        if torch.onnx.is_in_onnx_export():
            scores = (q_p * self.scale) @ k_p.transpose(-1, -2)
            if mask is not None:
                scores = scores.masked_fill(~mask, -torch.inf)
            weights = scores.softmax(dim=-1)
            out = weights @ v
        else:
            out = F.scaled_dot_product_attention(q_p, k_p, v, attn_mask=mask, scale=self.scale)
        return self.out_proj(out.transpose(1, 2).reshape(b, n, d))


class AttnResBlock(nn.Module):
    """
    集成 Attention Residuals (AttnRes) 理念的改进块。
    核心逻辑：将固定权重的残差累加替换为基于输入的动态 Softmax 聚合，
    解决深层网络中的贡献稀释（Dilution）问题。
    """

    def __init__(self, dim, num_heads, n_streams):
        super().__init__()
        self.n_streams = n_streams

        # 核心特征变换路径
        self.norm1 = RMSNorm(dim)
        self.attn = PoPE2DAttention(dim, num_heads)
        self.norm2 = RMSNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 3 * dim),
            nn.ReLU(inplace=True),
            nn.Linear(3 * dim, dim)
        )

        # 多流转换系数 (近似 Sinkhorn / Attention Residuals 中的跨层权重)
        # 允许每一层根据当前输入 Content 动态决定从哪些流读取/写入信息
        self.mhc_mixer = nn.Linear(dim, n_streams * n_streams)

        # LayerScale: 用于稳定极深网络的训练
        self.gamma = nn.Parameter(torch.full((dim,), 1e-5))

    def forward(self, x_stream, board_size, windows=None, shifted=False):
        """
        x_stream: (B, L, N, D) -> Batch, SeqLen, NumStreams, Dim
        """
        B, L, N, D = x_stream.shape

        # 1. 跨流聚合 (Cross-stream Aggregation)
        # 将多个流的信息汇聚，作为当前层处理的 Query 背景
        combined_input = x_stream.mean(dim=2)

        # 2. 变换层计算
        normalized = self.norm1(combined_input)
        if windows is None:
            attn_out = self.attn(normalized, board_size)
        else:
            attn_out = windows(normalized, board_size, shifted, self.attn)
        ffn_out = self.mlp(self.norm2(combined_input + attn_out))
        # 增量信息 (New Content)
        delta = (attn_out + ffn_out) * self.gamma

        # 3. 动态残差连接 (AttnRes 核心逻辑)
        # 计算输入相关的混合权重矩阵，实现非等权的层间/流间信息整合
        mixer_logits = self.mhc_mixer(combined_input).view(B, L, N, N)
        mixer_weights = F.softmax(mixer_logits, dim=-1)

        x_stream_reshaped = x_stream.view(-1, N, D)
        # 线性变换流状态：x_next = Softmax(W) * x_prev
        x_stream_next = torch.bmm(mixer_weights.view(-1, N, N), x_stream_reshaped)
        x_stream_next = x_stream_next.view(B, L, N, D)

        # 将新特征 delta 以残差形式注入所有流
        return x_stream_next + delta.unsqueeze(2)


class AttentionWindows(nn.Module):
    """Pack real board squares into contiguous windows. Shift the seams on alternate blocks."""

    def __init__(self, legacy=False):
        super().__init__()
        self.legacy = legacy
        for size in range(9, MAX_BOARD_SIZE + 1):
            tile = self.width(size)
            for shifted in (False, True):
                offset = tile // 2 if shifted else 0
                starts = list(range(-offset, size, tile))
                squares, restore = [], [0] * size**2
                for top in starts:
                    for left in starts:
                        # Slide edge windows inwards. Each query owns one output even
                        # where windows overlap, and no padded key enters a softmax.
                        y0 = min(max(top, 0), size - tile)
                        x0 = min(max(left, 0), size - tile)
                        base = len(squares)
                        for y in range(y0, y0 + tile):
                            for x in range(x0, x0 + tile):
                                squares.append(y * size + x)
                                if top <= y < top + tile and left <= x < left + tile:
                                    restore[y * size + x] = base + (y - y0) * tile + x - x0
                self.register_buffer(f"take_{size}_{int(shifted)}", torch.tensor(squares), persistent=False)
                self.register_buffer(f"back_{size}_{int(shifted)}", torch.tensor(restore), persistent=False)

    def width(self, size):
        return math.ceil(size / math.ceil(size / 8)) if self.legacy else min(8, size)

    def forward(self, x, size, shifted, attention):
        batch, _, dim = x.shape
        tile = self.width(size)
        take = getattr(self, f"take_{size}_{int(shifted)}")
        back = getattr(self, f"back_{size}_{int(shifted)}")
        windows = x.index_select(1, take).reshape(-1, tile**2, dim)
        out = attention(windows, tile).reshape(batch, -1, dim)
        return out.index_select(1, back)


class SlidingNeighborhood(nn.Module):
    """Give each square the same centered offsets, clipped at the board edges."""

    def __init__(self, width=NEIGHBORHOOD_WIDTH):
        super().__init__()
        self.width = width
        for size in range(width // 2 + 2, MAX_BOARD_SIZE + 1):
            squares = size**2
            indices = torch.arange(squares)
            distance = (indices[:, None] // size - indices[None, :] // size).abs().maximum(
                (indices[:, None] % size - indices[None, :] % size).abs())
            # An aligned row stride permits the CUDA memory-efficient SDPA kernel.
            mask = torch.zeros(squares, (squares + 7) // 8 * 8, dtype=torch.bool)
            mask[:, :squares] = distance <= width // 2
            self.register_buffer(f"mask_{size}", mask, persistent=False)

    def forward(self, x, size, _shifted, attention):
        mask = getattr(self, f"mask_{size}", None)
        return attention(x, size, None if mask is None else mask[:, :size**2])


class PiChessNet(nn.Module):
    def __init__(
        self,
        num_layers=MODEL_DEFAULTS["num_layers"],
        num_filters=MODEL_DEFAULTS["num_filters"],
        num_heads=MODEL_DEFAULTS["num_heads"],
        n_streams=MODEL_DEFAULTS["n_streams"],
    ):
        super().__init__()
        if min(num_layers, num_filters, num_heads, n_streams) <= 0 or num_filters % (2 * num_heads):
            raise ValueError("模型层数、宽度、头数和流数必须为正，且每个注意力头的宽度须为偶数。")
        self.architecture = dict(num_layers=num_layers, num_filters=num_filters, num_heads=num_heads, n_streams=n_streams)
        self.n_streams = n_streams
        self.local_attention = True
        self.windows = SlidingNeighborhood()
        self.input_projection = nn.Sequential(
            nn.Linear(NUM_INPUT_CHANNELS + 2, num_filters),
            nn.ReLU(inplace=True),
            nn.Linear(num_filters, num_filters),
        )
        self.blocks = nn.ModuleList(
            AttnResBlock(num_filters, num_heads, n_streams)
            for _ in range(num_layers)
        )
        self.final_norm = RMSNorm(num_filters)
        self.policy_head = nn.Linear(num_filters, 2 * len(Action))
        self.value_head = nn.Sequential(
            nn.Linear(2 * num_filters, num_filters),
            nn.ReLU(inplace=True),
            nn.Linear(num_filters, 1),
        )

        indices = torch.arange(MAX_BOARD_SIZE, dtype=torch.float32)
        y, x = torch.meshgrid(indices, indices, indexing="ij")
        self.register_buffer("grid_coords", torch.stack([x, y]), persistent=False)

    def forward(self, planes):
        batch, _, board_size, _ = planes.shape
        if torch.onnx.is_in_onnx_export():
            # Each export fixes the spatial dimensions and keeps the batch axis dynamic.
            board_size = int(board_size)
        coords = self.grid_coords[:, :board_size, :board_size] * (2 / (board_size - 1)) - 1
        coords = coords.unsqueeze(0).expand(batch, -1, -1, -1)
        tokens = torch.cat([planes, coords], dim=1).flatten(2).transpose(1, 2)
        tokens = self.input_projection(tokens)
        streams = tokens.unsqueeze(2).repeat(1, 1, self.n_streams, 1)
        for i, block in enumerate(self.blocks):
            local = self.local_attention and i + 1 < len(self.blocks)
            if isinstance(self.windows, AttentionWindows):
                local = local and board_size > (9 if self.windows.legacy else 8)
            streams = block(streams, board_size, self.windows if local else None, bool(i % 2))
        tokens = self.final_norm(streams.mean(dim=2))
        policy, softpolicy = self.policy_head(tokens).transpose(1, 2).chunk(2, dim=1)
        action_count = len(Action) * board_size**2
        pooled = torch.cat((tokens.mean(dim=1), tokens.amax(dim=1)), dim=1)
        value = self.value_head(pooled).tanh()
        return policy.reshape(batch, action_count), softpolicy.reshape(batch, action_count), value


def encode_boards(boards, count=None):
    if count is None:
        count = len(boards)
    if count == 0:
        return torch.empty(0, NUM_INPUT_CHANNELS, DEFAULT_BOARD_SIZE, DEFAULT_BOARD_SIZE)
    size = boards[0].size
    data = boards_to_tensor_data(boards, count)
    return torch.frombuffer(data, dtype=torch.float32).reshape(count, NUM_INPUT_CHANNELS, size, size)


def save_checkpoint(path, model, generation):
    temporary = path.with_suffix(".tmp")
    version = MODEL_VERSION if isinstance(model.windows, SlidingNeighborhood) else (4 if model.windows.legacy else 5)
    torch.save({"version": version, "local_attention": model.local_attention, "generation": generation, "architecture": model.architecture,
                "weights": model.state_dict()}, temporary)
    temporary.replace(path)


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("version") not in (2, 3, 4, 5, MODEL_VERSION):
        raise ValueError(f"需要可变棋盘版的 PyTorch 检查点：{path}")
    weights = checkpoint["weights"]
    architecture = checkpoint.get("architecture")
    if not isinstance(architecture, dict) or architecture.keys() != MODEL_DEFAULTS.keys():
        raise ValueError(f"模型结构参数不兼容：{path}")
    model = PiChessNet(**architecture).to(device)
    if checkpoint["version"] < MODEL_VERSION:
        model.windows = AttentionWindows(legacy=checkpoint["version"] < 5).to(device)
    model.local_attention = checkpoint.get("local_attention", checkpoint["version"] >= 3)
    if checkpoint["version"] < 4:
        old = weights["value_head.0.weight"]
        weights["value_head.0.weight"] = torch.cat((old, torch.zeros_like(old)), dim=1)
    model.load_state_dict(weights)
    return model.eval()


def latest_generation(run_dir=RUN_DIR, trained_only=False):
    generations = [
        path for path in run_dir.glob("gen-*")
        if path.name[4:].isdigit() and (path / "model.pt").is_file()
        and (not trained_only or int(path.name[4:]) > 0)
    ]
    return max(generations, key=lambda path: int(path.name[4:]), default=None)


class TorchBackend:
    def __init__(self, model_path=None, *, cuda_dtype=torch.float32):
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        self.device = torch.device("cuda" if model_path is not None and torch.cuda.is_available() else "cpu")
        self.dtype = cuda_dtype if self.device.type == "cuda" else torch.float32
        self.network = PiChessNet().eval() if model_path is None else load_checkpoint(model_path, self.device)
        self.network.to(dtype=self.dtype)

    @torch.inference_mode()
    def __call__(self, inputs):
        return self.network(inputs.to(device=self.device, dtype=self.dtype))


class SelfplayTorchBackend(TorchBackend):
    """Replay hot inference shapes without relaunching every layer from Python."""

    def __init__(self, path):
        super().__init__(path, cuda_dtype=torch.float16)
        self.size = None
        self.graphs = {}
        self.calls = {}

    @torch.inference_mode()
    def __call__(self, inputs):
        count, channels, size, _ = inputs.shape
        if self.size != size:
            self.graphs.clear()
            self.calls.clear()
            self.size = size
        if self.device.type != "cuda":
            return super().__call__(inputs)
        # Round short tails up to a reusable shape. Ignore one-off requests.
        bucket = next((b for b in (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256) if count <= b), count)
        if bucket not in self.graphs:
            hits = self.calls.get(bucket, 0) + 1
            self.calls[bucket] = hits
            if hits < 8 or bucket > 256:
                return super().__call__(inputs)
            try:
                fixed = torch.zeros(bucket, channels, size, size, device=self.device, dtype=self.dtype)
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(stream):
                    self.network(fixed)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    outputs = self.network(fixed)
                self.graphs[bucket] = (fixed, graph, outputs)
            except (RuntimeError, torch.OutOfMemoryError) as error:
                # Some CUDA builds/operators do not support capture.
                print(f"  {size}×{size} 批量 {bucket} 使用普通 PyTorch 推理：{error}", flush=True)
                self.graphs[bucket] = None
        entry = self.graphs[bucket]
        if entry is None:
            return super().__call__(inputs)
        fixed, graph, outputs = entry
        fixed[:count].copy_(inputs)
        graph.replay()
        # The search consumes these views before requesting its next batch.
        return tuple(output[:count] for output in outputs)
