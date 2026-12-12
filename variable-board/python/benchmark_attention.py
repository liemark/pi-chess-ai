"""Compare attention implementations on the same checkpoint and replay data."""

import argparse
from collections import defaultdict
from contextlib import nullcontext
import copy
import ctypes
import hashlib
from itertools import count
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pichess_game import Action, Board, MAX_BOARD_SIZE, MIN_BOARD_SIZE, NUM_INPUT_CHANNELS
from pichess_model import (
    MODEL_VERSION, PiChessNet, PoPE2DAttention, SelfplayTorchBackend, TorchBackend,
    encode_boards, exported_model_dir, load_checkpoint,
)
from pichess_replay import read_wave_stats
from pichess_search import search_position
from pichess_selfplay import Game, selfplay_games
from pichess_train import train
from pichess_training_config import read_settings, size_batch_limit


VARIANTS = (
    "dense9", "dense7", "dense5", "halo9", "global", "linear",
    "one-stream", "dense9-graph", "one-stream-graph", "dense9-gui-graph",
    "no-final-attention", "no-final-block",
    "global-softmax-first", "global-linear-last", "global-linear-all", "global-three",
    "coordattn-xy", "coordattn-no-xy", "coordattn-raw-xy", "coordattn-centered-xy",
)
GLOBAL_VARIANTS = ("global", "global-linear-last", "global-softmax-first", "global-linear-all")
COORDATTN_VARIANTS = {"coordattn-xy": "normalized", "coordattn-no-xy": "none",
                      "coordattn-raw-xy": "raw", "coordattn-centered-xy": "centered"}


class GroupedAttention(PoPE2DAttention):
    """Group queries while preserving every square's exact sliding neighborhood."""

    def __init__(self, original, size, tile, radius):
        super().__init__(original.dim, original.num_heads)
        self.load_state_dict(original.state_dict())
        query_indices, key_indices, masks, restore = [], [], [], [0] * (size**2)
        for top in range(0, size, tile):
            for left in range(0, size, tile):
                queries = [(y, x) for y in range(top, top + tile) for x in range(left, left + tile)]
                keys = [(y, x) for y in range(top - radius, top + tile + radius)
                        for x in range(left - radius, left + tile + radius)]
                valid_keys = [0 <= y < size and 0 <= x < size for y, x in keys]
                group_mask = []
                for y, x in queries:
                    valid_query = 0 <= y < size and 0 <= x < size
                    if valid_query:
                        restore[y * size + x] = len(query_indices)
                    query_indices.append(y * size + x if valid_query else 0)
                    group_mask.append([
                        valid and (not valid_query or max(abs(y - ky), abs(x - kx)) <= radius)
                        for (ky, kx), valid in zip(keys, valid_keys)
                    ])
                key_indices.extend(y * size + x if valid else 0 for (y, x), valid in zip(keys, valid_keys))
                masks.append(group_mask)
        self.register_buffer("query_indices", torch.tensor(query_indices), persistent=False)
        self.register_buffer("key_indices", torch.tensor(key_indices), persistent=False)
        self.register_buffer("restore", torch.tensor(restore), persistent=False)
        self.register_buffer("allowed", torch.tensor(masks), persistent=False)
        self.groups, self.queries, self.keys = self.allowed.shape

    def forward(self, x, board_size, mask=None):
        b, n, d = x.shape
        h, hd = self.num_heads, self.head_dim
        q, k, v = self.qkv_proj(x).view(b, n, 3, h, hd).permute(2, 0, 3, 1, 4).unbind(0)
        cos_p, sin_p = (p.to(q.dtype) for p in self.pos_manager.get_sincos(board_size))
        q, k = q.relu(), k.relu()
        q = torch.cat((q * cos_p, q * sin_p), dim=-1)
        k = torch.cat((k * cos_p, k * sin_p), dim=-1)
        q = q.index_select(2, self.query_indices).reshape(b, h, self.groups, self.queries, 2 * hd)
        k = k.index_select(2, self.key_indices).reshape(b, h, self.groups, self.keys, 2 * hd)
        v = v.index_select(2, self.key_indices).reshape(b, h, self.groups, self.keys, hd)
        scores = (q * self.scale) @ k.transpose(-1, -2)
        out = scores.masked_fill(~self.allowed, -torch.inf).softmax(dim=-1) @ v
        out = out.reshape(b, h, -1, hd).index_select(2, self.restore)
        return self.out_proj(out.transpose(1, 2).reshape(b, n, d))


class LinearAttention(PoPE2DAttention):
    """Normalize a positive PoPE kernel by its row sum without forming its matrix."""

    def forward(self, x, board_size, mask=None):
        b, n, d = x.shape
        h, hd = self.num_heads, self.head_dim
        q, k, v = self.qkv_proj(x).view(b, n, 3, h, hd).permute(2, 0, 3, 1, 4).unbind(0)
        cos_p, sin_p = (p.to(q.dtype) * (0.5**0.5) for p in self.pos_manager.get_sincos(board_size))
        q, k = q.relu(), k.relu()
        q = torch.cat((q, q * cos_p, q * sin_p), dim=-1)
        k = torch.cat((k, k * cos_p, k * sin_p), dim=-1)
        values = torch.cat((v, torch.ones_like(v[..., :1])), dim=-1)
        totals = q @ ((k / n).transpose(-1, -2) @ values)
        out = totals[..., :-1] / totals[..., -1:].clamp_min(1e-4)
        return self.out_proj(out.transpose(1, 2).reshape(b, n, d))


class OneStreamNet(PiChessNet):
    """Identical streams stay identical under row-normalized mixing and shared deltas."""

    def forward(self, planes):
        batch, _, board_size, _ = planes.shape
        if torch.onnx.is_in_onnx_export():
            board_size = int(board_size)
        coords = self.grid_coords[:, :board_size, :board_size] * (2 / (board_size - 1)) - 1
        coords = coords.unsqueeze(0).expand(batch, -1, -1, -1)
        tokens = self.input_projection(torch.cat([planes, coords], dim=1).flatten(2).transpose(1, 2))
        neighborhood = self.windows.mask(board_size)
        for index, block in enumerate(self.blocks):
            mask = neighborhood if index < len(self.blocks) - 1 else None
            attn = block.attn(block.norm1(tokens), board_size, mask)
            ffn = block.mlp(block.norm2(tokens + attn))
            tokens = tokens + (attn + ffn) * block.gamma
        tokens = self.final_norm(tokens)
        policy, softpolicy = self.policy_head(tokens).transpose(1, 2).chunk(2, dim=1)
        pooled = torch.cat((tokens.mean(dim=1), tokens.amax(dim=1)), dim=1)
        action_count = len(Action) * board_size**2
        return policy.reshape(batch, action_count), softpolicy.reshape(batch, action_count), self.value_head(pooled).tanh()


class SkipBlock(nn.Module):
    def forward(self, tokens, board_size, mask):
        return tokens


class SingleCoordinateAttention(nn.Module):
    """A two-head attention layer whose output channels serve as the readouts."""

    def __init__(self, size, coordinates, *, coordinate_channels=2):
        super().__init__()
        self.heads = 2
        self.head_dim = 8
        self.width = self.heads * self.head_dim
        channels = NUM_INPUT_CHANNELS + coordinate_channels
        outputs = 2 * len(Action) + 1
        self.qkv = nn.Linear(channels, 3 * self.width)
        self.output = nn.Linear(self.width, outputs)
        self.board_size = size
        for size in range(MIN_BOARD_SIZE, MAX_BOARD_SIZE + 1):
            axis = torch.arange(size, dtype=torch.float32)
            if coordinates == "normalized":
                axis = torch.linspace(-1, 1, size)
            elif coordinates in ("centered", "six"):
                axis -= (size - 1) / 2
            y, x = torch.meshgrid(axis, axis, indexing="ij")
            coords = torch.stack((x, y))
            if coordinates == "none":
                coords.zero_()
            if coordinates == "four":
                coords = torch.stack((x, size - 1 - x, y, size - 1 - y))
            elif coordinates == "six":
                offset = (size - 1) / 2
                coords = torch.stack((x, y, x + offset, offset - x, y + offset, offset - y))
            missing = coordinate_channels - len(coords)
            if missing:
                coords = torch.cat((coords, coords.new_zeros((missing, size, size))))
            self.register_buffer(f"coords_{size}", coords, persistent=False)

    @property
    def coords(self):
        return getattr(self, f"coords_{self.board_size}")

    def forward(self, planes):
        batch = planes.shape[0]
        size = int(planes.shape[-1]) if torch.onnx.is_in_onnx_export() else planes.shape[-1]
        coords = getattr(self, f"coords_{size}").unsqueeze(0).expand(batch, -1, -1, -1)
        tokens = torch.cat((planes, coords), dim=1).flatten(2).transpose(1, 2)
        qkv = self.qkv(tokens).reshape(batch, -1, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if torch.onnx.is_in_onnx_export():
            scores = (q * self.head_dim ** -0.5) @ k.transpose(-1, -2)
            attended = scores.softmax(dim=-1) @ v
        else:
            attended = F.scaled_dot_product_attention(q, k, v)
        outputs = self.output(attended.transpose(1, 2).reshape(batch, -1, self.width)).transpose(1, 2)
        policy, softpolicy, value = outputs.split((len(Action), len(Action), 1), dim=1)
        pooled = (value.mean(dim=-1) + value.amax(dim=-1)) * 0.5
        return policy.flatten(1), softpolicy.flatten(1), pooled.tanh()


def variant_model(checkpoint, name, size, seed=None):
    if name in COORDATTN_VARIANTS:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed if seed is not None else 0)
            return SingleCoordinateAttention(size, COORDATTN_VARIANTS[name]).eval()
    model = load_checkpoint(checkpoint)
    if seed is not None:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = PiChessNet(**model.architecture)
    if name.startswith("one-stream"):
        collapsed = OneStreamNet(**model.architecture)
        collapsed.load_state_dict(model.state_dict())
        model = collapsed
    if name in ("dense5", "dense7"):
        radius = int(name[-1]) // 2
        squares = size**2
        y, x = torch.arange(squares).div(size, rounding_mode="floor"), torch.arange(squares) % size
        mask = torch.zeros(squares, (squares + 7) // 8 * 8, dtype=torch.bool)
        mask[:, :squares] = ((y[:, None] - y).abs() <= radius) & ((x[:, None] - x).abs() <= radius)
        setattr(model.windows, f"mask_{size}", mask)
    if name in GLOBAL_VARIANTS or name == "global-three":
        setattr(model.windows, f"mask_{size}", None)
    if name == "global-three":
        model.blocks = model.blocks[:3]
        model.architecture["num_layers"] = len(model.blocks)
    if name == "halo9" and size > 5:
        for block in model.blocks[:-1]:
            block.attn = GroupedAttention(block.attn, size, tile=4, radius=4)
    linear_layers = {"linear": model.blocks[-1:], "global-softmax-first": model.blocks[1:],
                     "global-linear-last": model.blocks[-1:], "global-linear-all": model.blocks}
    for block in linear_layers.get(name, ()):
        original = block.attn
        block.attn = LinearAttention(original.dim, original.num_heads)
        block.attn.load_state_dict(original.state_dict())
    if name == "no-final-attention":
        with torch.no_grad():
            projection = model.blocks[-1].attn.out_proj
            projection.weight.zero_()
            projection.bias.zero_()
    if name == "no-final-block":
        model.blocks[-1] = SkipBlock()
    return model.eval()


def select_waves(run_dir):
    grouped = defaultdict(list)
    for path in sorted(run_dir.glob("gen-*/wave-*.zip"), reverse=True):
        stats = read_wave_stats(path)
        if stats["positions"]:
            grouped[stats["board_size"]].append(path)
    return grouped


def timing_boards(waves, size, slots, seed):
    """Replay real game prefixes, including positions immediately before a finish."""
    random = np.random.default_rng(seed)
    histories = []
    for path in waves:
        with ZipFile(path) as archive, archive.open("games.jsonl") as stream:
            histories.extend(json.loads(line)["moves"] for line in stream)
        if len(histories) >= slots:
            break
    boards = []
    for index in random.permutation(len(histories))[:slots]:
        moves = histories[index]
        # Half late-game starts make it possible to observe actual queue refills
        # at the configured budgets in a bounded benchmark.
        ply = max(0, len(moves) - int(random.integers(1, 4))) if len(boards) % 2 else int(random.integers(len(moves)))
        board = Board.initial(size)
        for move in moves[:ply]:
            at = move["at"]
            square = (int(at[1:]) - 1) * size + ord(at[0]) - ord("A")
            board = board.play(Action[move["action"].upper()].at(square, size))
        boards.append(board)
    return boards


class GraphBackend:
    """Capture fixed inference shapes and reuse buffers for near-full requests."""

    def __init__(self, backend, size, slots, dtype, context_factory=None):
        self.entries = {}
        self.backend = backend
        self.slots = slots
        for count in {1, slots}:
            captured_backend = context_factory() if context_factory is not None else backend
            fixed = torch.zeros((count, NUM_INPUT_CHANNELS, size, size), device="cuda", dtype=dtype)
            staging = torch.empty(fixed.shape, dtype=dtype, pin_memory=True)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), torch.inference_mode():
                for _ in range(3):
                    captured_backend(fixed)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = captured_backend(fixed)
            torch.cuda.current_stream().wait_stream(stream)
            self.entries[count] = (fixed, staging, graph, output, captured_backend)

    def __call__(self, inputs):
        count = len(inputs)
        if count != 1 and count < self.slots * 0.875:
            return self.backend(inputs)
        fixed, staging, graph, output, _ = self.entries[1 if count == 1 else self.slots]
        staging[:count].copy_(inputs)
        fixed[:count].copy_(staging[:count], non_blocking=True)
        graph.replay()
        return tuple(tensor[:count] for tensor in output)


def build_backend(model, output, name, size, slots, backend):
    if backend == "torch":
        with patch("pichess_model.load_checkpoint", return_value=copy.deepcopy(model).cuda()):
            return SelfplayTorchBackend(Path("benchmark.pt"))
    from pichess_trt import TensorRTBackend, build_engine

    plan = output / f"{name.removesuffix('-graph')}-{size}-v{MODEL_VERSION}.plan"
    if not plan.exists():
        with (patch("pichess_trt.load_checkpoint", return_value=model),
              patch("pichess_trt.verify_engine", verify_benchmark_engine)):
            build_engine(None, plan.with_suffix(".onnx"), plan, slots, slots,
                         output / f"timing-{size}.cache", board_size=size)
    network = TensorRTBackend(plan, board_size=size)
    if name.endswith("-graph"):
        captured = GraphBackend(network, size, slots, network.dtypes["board"],
                                context_factory=lambda: TensorRTBackend(plan, board_size=size))
        verify_graph(captured, network, size, slots)
        return captured
    return network


@torch.inference_mode()
def verify_graph(captured, backend, size, slots):
    empty = Board.initial(size)
    played = empty.play(Action.PLACE_WHOLE.at((size // 2) * (size + 1), size))
    for count in sorted({1, slots}):
        inputs = encode_boards([played if index % 2 == 0 else empty for index in range(count)])
        for actual, reference in zip(captured(inputs), backend(inputs)):
            torch.testing.assert_close(actual, reference)
        torch.cuda.synchronize()


@torch.inference_mode()
def verify_gui_graph(backend, model, size):
    empty = Board.initial(size)
    played = empty.play(Action.PLACE_WHOLE.at((size // 2) * (size + 1), size))
    for board in [empty] * 8 + [played, empty]:
        inputs = encode_boards([board])
        for actual, reference in zip(backend(inputs), model(inputs.cuda())):
            torch.testing.assert_close(actual, reference)
    if backend.graphs.get(1) is None:
        raise RuntimeError("GUI CUDA graph capture fell back to eager inference")


@torch.inference_mode()
def verify_benchmark_engine(model, path, max_batch, size):
    from pichess_trt import TensorRTBackend

    backend = TensorRTBackend(path, board_size=size)
    empty = Board.initial(size)
    middle = (size // 2) * (size + 1)
    position = empty.play(Action.PLACE_WHOLE.at(middle, size))
    position = position.play(Action.KEEP_LARGE.at(middle, size))
    boards = [empty, position, position.play(Action.PLACE_SMALL.at(middle + 1, size))]
    max_error = 0.0
    production_mismatches = 0
    for count in sorted({1, min(3, max_batch), max_batch}):
        inputs = encode_boards([boards[index % len(boards)] for index in range(count)])
        for reference, output in zip(model(inputs), backend(inputs)):
            actual = output.float().cpu()
            production_mismatches += int((~torch.isclose(actual, reference, atol=0.025, rtol=0.025)).sum())
            max_error = max(max_error, float((reference - actual).abs().max()))
            torch.testing.assert_close(actual, reference, atol=0.075, rtol=0.05)
    print(f"TensorRT {path.name}: max abs error {max_error:.5f}, production tolerance mismatches {production_mismatches}",
          flush=True)


@torch.inference_mode()
def time_single(backend, size, boards, budget):
    opening = Board.initial(size)
    single = [opening, *boards[:5]]
    for _ in range(12):
        backend(encode_boards([opening]))
    torch.cuda.synchronize()
    durations, evaluated = [], []
    for board in single:
        calls = 0

        def infer(inputs):
            nonlocal calls
            calls += len(inputs)
            return backend(inputs)

        started = perf_counter()
        search_position(board, infer, budget)
        durations.append(perf_counter() - started)
        evaluated.append(calls)
    full_budget = [seconds * 1000 for seconds, rows in zip(durations, evaluated) if rows == budget]
    return dict(single_ms=[value * 1000 for value in durations], single_rows=evaluated,
                single_ms_per_row=1000 * sum(durations) / sum(evaluated),
                single_full_budget_median_ms=median(full_budget) if full_budget else None)


@torch.inference_mode()
def time_solo_game(backend, size, settings):
    budget = settings["shallow"]
    stats = {}
    started = perf_counter()
    game, = selfplay_games(backend, [0], size, 1, budget, budget + 1, settings["seed"], stats,
                           opening_moves=settings["opening_moves"], deep_probability=0.0)
    elapsed = perf_counter() - started
    return dict(plies=len(game.moves), requests=stats["positions"], seconds=elapsed,
                ms_per_ply=elapsed * 1000 / len(game.moves), requests_s=stats["positions"] / elapsed)


def gui_backend(model, checkpoint, output, name, size):
    if name == "dense9-gui-graph":
        from pichess_opponent import ModelOpponent

        opponent = ModelOpponent()
        opponent._prepare(checkpoint.parent, "auto", 2, size)
        if not isinstance(opponent.backend, SelfplayTorchBackend):
            raise ValueError(f"The production GUI selects {opponent.name} for {size}×{size}")
        verify_gui_graph(opponent.backend, model.cuda(), size)
        return opponent.backend, "torch-cuda-fp32-production-graph"
    existing_onnx = exported_model_dir(checkpoint.parent, size) / "model.onnx"
    if existing_onnx.exists():
        from pichess_onnx import OnnxBackend, export_onnx

        path = export_onnx(model, output / f"gui-{name}-{size}.onnx", board_size=size)
        return OnnxBackend(path, board_size=size), "onnx-cpu"
    with patch("pichess_model.load_checkpoint", return_value=model.cuda()):
        backend = TorchBackend(checkpoint)
    if name.endswith("-graph"):
        captured = GraphBackend(backend, size, 1, torch.float32)
        verify_graph(captured, backend, size, 1)
        backend = captured
    return backend, "torch-cuda-fp32"


@torch.inference_mode()
def time_search(backend, size, slots, boards, settings, steps):
    single = time_single(backend, size, boards, settings["shallow"])
    opening_batch = encode_boards([Board.initial(size)] * slots)
    for _ in range(12):
        backend(opening_batch)
    torch.cuda.synchronize()
    stats = {}
    snapshot = {}
    start = end = 0.0
    warm = 64
    requests = 0

    def batched(inputs):
        nonlocal start, end, requests
        if stats["batches"] == warm:
            start = perf_counter()
            snapshot.update(stats)
        if stats["batches"] >= warm:
            requests += len(inputs)
        return backend(inputs)

    def stop():
        nonlocal end
        if stats["batches"] >= warm + steps:
            end = perf_counter()
            return True
        return False

    def seeded_game(game_id, random, board):
        return Game(game_id, random, boards[game_id % len(boards)] if game_id < slots else board)

    with patch("pichess_selfplay.Game", seeded_game):
        for _ in selfplay_games(batched, count(), size, slots, settings["shallow"], settings["deep"],
                                settings["seed"], stats, opening_moves=settings["opening_moves"],
                                deep_probability=settings["deep_probability"], stop=stop):
            pass
    seconds = end - start
    return dict(**single,
                queue_seconds=seconds, queue_rows=requests, queue_rows_s=requests / seconds,
                queue_batches=steps, queue_average_batch=requests / steps, slots=slots,
                queue_full_batches=stats["full_batches"] - snapshot["full_batches"],
                queue_refills=stats["refills"] - snapshot["refills"],
                queue_with_reserve=stats["queued_batches"] - snapshot["queued_batches"])


def dataset(waves, output, train_rows, validation_rows, seed):
    random = np.random.default_rng(seed)
    splits = [[], []]
    # Separate entire waves so positions from a single game cannot cross splits.
    for index, target_rows in enumerate((validation_rows, train_rows)):
        if target_rows == 0:
            continue
        selected = waves[:3] if index == 0 else waves[3:]
        collected = 0
        for wave in selected:
            with np.load(wave, allow_pickle=False) as source:
                values = source["values"]
                rows = random.permutation(len(values))[:target_rows - collected]
                positions = source["boards"].reshape(-1, ctypes.sizeof(Board))
                offsets = source["offsets"]
                actions, probabilities = source["actions"], source["probabilities"]
                spans = [slice(offsets[row], offsets[row + 1]) for row in rows]
                file = output / f"fit-{index}-{len(splits[index])}.npz"
                np.savez(file, board_size=source["board_size"], boards=positions[rows], values=values[rows],
                         offsets=np.cumsum([0, *(part.stop - part.start for part in spans)]),
                         actions=np.concatenate([actions[part] for part in spans]),
                         probabilities=np.concatenate([probabilities[part] for part in spans]))
                splits[index].append((file, 0))
                collected += len(rows)
                if collected == target_rows:
                    break
        if collected != target_rows:
            raise ValueError(f"Requested {target_rows} replay positions, found {collected}")
    return splits[1], splits[0]


def game_dataset(waves, output, train_games, validation_games, seed):
    """Keep all recorded deep-search positions of each selected game in one split."""
    random = np.random.default_rng(seed)
    candidates = []
    signatures = set()
    required = train_games + validation_games
    for path in waves:
        settings = json.loads((path.parent / "settings.json").read_text(encoding="utf-8"))
        with ZipFile(path) as archive, archive.open("games.jsonl") as stream:
            games = [json.loads(line) for line in stream]
        start = 0
        for game in games:
            moves = game["moves"]
            end = start + sum(move["simulations"] == settings["deep"] for move in moves)
            signature = tuple((move["at"], move["action"]) for move in moves)
            if end > start and signature not in signatures:
                candidates.append((path, game["game"], start, end))
                signatures.add(signature)
            start = end
        if start != read_wave_stats(path)["positions"]:
            raise ValueError(f"Game records and position counts differ in {path}")
        if len(candidates) >= required * 4:
            break
    if len(candidates) < required:
        raise ValueError(f"Requested {required} games, found {len(candidates)}")

    order = random.permutation(len(candidates))[:required]
    split = {}
    for label, indices in (("train", order[:train_games]), ("validation", order[train_games:])):
        if len(indices) == 0:
            split[label] = dict(positions=0, games=[])
            continue
        selected = sorted((candidates[index] for index in indices), key=lambda item: (item[0], item[2]))
        by_wave = defaultdict(list)
        for path, _, start, end in selected:
            by_wave[path].extend(range(start, end))
        positions, values, actions, probabilities, offsets = [], [], [], [], [0]
        for path, rows in by_wave.items():
            with np.load(path, allow_pickle=False) as source:
                boards = source["boards"].reshape(-1, ctypes.sizeof(Board))
                source_offsets = source["offsets"]
                board_size = source["board_size"]
                source_actions, source_probabilities = source["actions"], source["probabilities"]
                positions.append(boards[rows])
                values.append(source["values"][rows])
                for row in rows:
                    start, end = source_offsets[row:row + 2]
                    actions.append(source_actions[start:end])
                    probabilities.append(source_probabilities[start:end])
                    offsets.append(offsets[-1] + end - start)
        np.savez(output / f"games-{label}.npz", board_size=board_size, boards=np.concatenate(positions),
                 values=np.concatenate(values), actions=np.concatenate(actions), offsets=np.asarray(offsets),
                 probabilities=np.concatenate(probabilities))
        split[label] = dict(positions=len(offsets) - 1, games=[
            dict(wave=str(path), game=game, positions=end - start) for path, game, start, end in selected
        ])
    (output / "game-split.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    training = [(output / "games-train.npz", 0)] if train_games else []
    return training, [(output / "games-validation.npz", 0)], split


def evaluation_rows(model, shards, options, seed):
    from pichess_train import training_batches

    random = np.random.default_rng(seed)
    for shard, first in shards:
        for states, target, value in training_batches(shard, options.batch_size, random, first):
            states, target, value = (tensor.cuda() for tensor in (states, target, value))
            soft = (target / target.amax(dim=1, keepdim=True)).pow(1 / options.soft_policy_temperature)
            soft /= soft.sum(dim=1, keepdim=True)
            p, s, v = model(states)
            yield torch.stack((F.cross_entropy(p, target, reduction="none"),
                               F.cross_entropy(s, soft, reduction="none"), (v - value).square().flatten()), dim=1)


@torch.inference_mode()
def validation(model, shards, options, seed):
    totals = torch.zeros(3, device="cuda")
    count = 0
    for rows in evaluation_rows(model, shards, options, seed):
        totals += rows.sum(dim=0)
        count += len(rows)
    p, s, v = (totals / count).tolist()
    return dict(loss=p * options.policy_weight + s * options.soft_policy_weight + v * options.value_weight,
                policy=p, softpolicy=s, value=v, samples=count)


@torch.inference_mode()
def paired_validation(checkpoint, directory, variants, size, options):
    """Resample whole games, pairing the same held-out games across architectures."""
    split = json.loads((directory / "game-split.json").read_text(encoding="utf-8"))
    counts = np.asarray([game["positions"] for game in split["validation"]["games"]])
    total = counts.sum()
    order = np.random.default_rng(options.seed).permutation(total)
    starts = np.r_[0, np.cumsum(counts[:-1])]
    games = np.random.default_rng(options.seed + 1).integers(len(counts), size=(4000, len(counts)))
    denominators = counts[games].sum(axis=1)
    weights = np.array([options.policy_weight, options.soft_policy_weight, options.value_weight])
    game_losses = {}
    for name in variants:
        model = variant_model(checkpoint, name, size).cuda()
        model.load_state_dict(torch.load(directory / f"{name}.pt", map_location="cpu", weights_only=True))
        with patch("pichess_train.size_batch_limit", new=lambda limit, _size, **_kwargs: limit):
            batches = evaluation_rows(model, [(directory / "games-validation.npz", 0)], options, options.seed)
            rows = torch.cat(list(batches)).cpu().numpy() @ weights
        ordered = np.empty_like(rows)
        ordered[order] = rows
        game_losses[name] = np.add.reduceat(ordered, starts)
    baseline = game_losses[variants[0]]
    results = {}
    for name, losses in game_losses.items():
        delta = losses - baseline
        draws = delta[games].sum(axis=1) / denominators
        results[name] = dict(loss=float(losses.sum() / total), delta=float(delta.sum() / total),
                             ci95=np.quantile(draws, [0.025, 0.975]).tolist())
    return dict(size=size, baseline=variants[0], games=len(counts), positions=int(total),
                bootstrap_repeats=len(games), variants=results)


@torch.inference_mode()
def fitted_last_ablation(checkpoint, directory, size, options):
    model = variant_model(checkpoint, "global-linear-last", size).cuda()
    model.load_state_dict(torch.load(directory / "global-linear-last.pt", map_location="cpu", weights_only=True))
    training = [(directory / "games-train.npz", 0)]
    heldout = [(directory / "games-validation.npz", 0)]
    variants = {}

    def measure(label):
        variants[label] = dict(train=validation(model, training, options, options.seed),
                               validation=validation(model, heldout, options, options.seed))

    with patch("pichess_train.size_batch_limit", new=lambda limit, _size, **_kwargs: limit):
        measure("intact")
        projection = model.blocks[-1].attn.out_proj
        projection.weight.zero_()
        projection.bias.zero_()
        measure("no-final-attention")
        model.blocks[-1] = SkipBlock()
        measure("no-final-block")
    return dict(size=size, variants=variants)


def convergence(model, training, heldout, options, interval, checkpoint_path, full_microbatch):
    model.cuda()
    history = {}
    started = perf_counter()
    evaluation_seconds = 0.0
    decay_start = options.epochs * 0.5

    def learning_rate(epoch):
        decay = max(0, epoch - decay_start) / max(1, options.epochs - 1 - decay_start)
        return options.lr * (0.05 + 0.95 * (1 + math.cos(math.pi * decay)) / 2)

    def evaluate(epoch, _stats):
        nonlocal evaluation_seconds
        if epoch % interval and epoch not in (0, options.epochs):
            return
        before = perf_counter()
        model.eval()
        history[epoch] = dict(train=validation(model, training, options, options.seed),
                              validation=validation(model, heldout, options, options.seed))
        model.train()
        evaluation_seconds += perf_counter() - before
        metrics = history[epoch]
        print(f"  epoch {epoch}: train {metrics['train']['loss']:.4f}, "
              f"validation {metrics['validation']['loss']:.4f}", flush=True)

    evaluate(0, None)
    batch_context = (patch("pichess_train.size_batch_limit", new=lambda limit, _size, **_kwargs: limit)
                     if full_microbatch else nullcontext())
    with batch_context:
        _, epochs = train(model, training, options, options.seed, lambda: None, epoch_end=evaluate,
                          lr_schedule=learning_rate)
    elapsed = perf_counter() - started
    torch.save(model.state_dict(), checkpoint_path)
    best = min((epoch for epoch in history if epoch), key=lambda epoch: history[epoch]["validation"]["loss"])
    return dict(history=history, final=history[options.epochs], best_validation_epoch=best,
                best_validation=history[best], examples_s=sum(row["samples"] for row in epochs)
                / (elapsed - evaluation_seconds), train_seconds=elapsed - evaluation_seconds,
                batch_size=options.batch_size, epochs=options.epochs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", type=int, default=[9, 16, 25])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS)
    parser.add_argument("--mode", choices=("speed", "single", "fit", "ablate", "converge", "compare",
                                           "fitted-ablation"), required=True)
    parser.add_argument("--backend", choices=("trt", "torch"), default="trt")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--solo-game", action="store_true", help="Also time a complete single-slot game in single mode")
    parser.add_argument("--train-rows", type=int, default=8192)
    parser.add_argument("--validation-rows", type=int, default=1024)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--initialization", choices=("random", "checkpoint"), default="random")
    parser.add_argument("--fit-batch-size", type=int, help="Override the optimizer batch size for fit mode")
    parser.add_argument("--train-games", type=int, default=384)
    parser.add_argument("--validation-games", type=int, default=96)
    parser.add_argument("--evaluate-every", type=int, default=10)
    parser.add_argument("--reuse-game-split", action="store_true", help="Use the previously written game split")
    parser.add_argument("--fit-full-microbatch", action="store_true")
    args = parser.parse_args()
    if args.epochs is None:
        args.epochs = 60 if args.mode == "converge" else 3
    if args.fit_batch_size is None and args.mode in ("converge", "compare", "fitted-ablation"):
        args.fit_batch_size = 128
    if args.variants is None:
        args.variants = ("dense9", "dense7", "dense5", "global", "linear")
        if args.mode in ("converge", "compare"):
            args.variants = GLOBAL_VARIANTS
        if args.mode == "ablate":
            args.variants = ("dense9", "no-final-attention", "no-final-block", "linear")
        if args.mode == "speed":
            args.variants += ("halo9", "one-stream")
            if args.backend == "trt":
                args.variants += ("dense9-graph",)
    if min(args.steps, args.repeats, args.train_rows, args.validation_rows, args.epochs,
           args.train_games, args.validation_games, args.evaluate_every) < 1:
        parser.error("steps, repeats, replay sample counts and epochs must be positive")
    if args.mode == "converge" and args.epochs < 2:
        parser.error("convergence mode needs at least two epochs")
    torch.set_num_threads(4)
    settings = read_settings()
    options = SimpleNamespace(**(settings | {"epochs": args.epochs}))
    if args.fit_batch_size is not None:
        if args.fit_batch_size < 1:
            parser.error("fit batch size must be positive")
        options.batch_size = args.fit_batch_size
    groups = select_waves(args.checkpoint.parent.parent)
    args.output.mkdir(parents=True, exist_ok=True)
    with args.checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = {"checkpoint_sha256": digest, "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__, "settings": settings}
    manifest = args.output / "benchmark-settings.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != metadata:
        parser.error("Use a different output directory for another checkpoint, GPU, or configuration")
    manifest.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.mode in ("compare", "fitted-ablation"):
        filename = "paired-validation.jsonl" if args.mode == "compare" else "fitted-last-ablation.jsonl"
        with (args.output / filename).open("w", encoding="utf-8") as report:
            for size in args.sizes:
                directory = args.output / f"convergence-{size}"
                if args.mode == "compare":
                    result = paired_validation(args.checkpoint, directory, args.variants, size, options)
                else:
                    result = fitted_last_ablation(args.checkpoint, directory, size, options)
                line = json.dumps(result)
                print(line, flush=True)
                report.write(line + "\n")
        return
    backend_name = args.backend if args.mode == "speed" else "torch"
    if args.mode == "single":
        backend_name = "gui-auto"
    report_name = f"fit-{args.initialization}-{backend_name}" if args.mode == "fit" else f"{args.mode}-{backend_name}"
    with (args.output / f"{report_name}.jsonl").open("a", encoding="utf-8") as report:
        for size in args.sizes:
            slots = size_batch_limit(settings["parallel"], size)
            if args.mode == "converge":
                directory = args.output / f"convergence-{size}"
                directory.mkdir(exist_ok=True)
                if args.reuse_game_split:
                    split = json.loads((directory / "game-split.json").read_text(encoding="utf-8"))
                    training = [(directory / "games-train.npz", 0)]
                    heldout = [(directory / "games-validation.npz", 0)]
                else:
                    training, heldout, split = game_dataset(groups[size], directory, args.train_games,
                                                            args.validation_games, options.seed)
            elif args.mode in ("fit", "ablate"):
                directory = args.output / f"fit-{size}"
                directory.mkdir(exist_ok=True)
                train_rows = args.train_rows if args.mode == "fit" else 0
                training, heldout = dataset(groups[size], directory, train_rows, args.validation_rows, options.seed)
            else:
                boards = timing_boards(groups[size], size, slots, options.seed)
            for name in args.variants:
                seed = options.seed if args.mode == "converge" or (
                    args.mode == "fit" and args.initialization == "random") else None
                model = variant_model(args.checkpoint, name, size, seed)
                if args.mode == "converge":
                    print(f"{size}x{size} {name}: {split['train']['positions']} train / "
                          f"{split['validation']['positions']} validation positions", flush=True)
                    checkpoint_path = directory / f"{name}.pt"
                    result = convergence(model, training, heldout, options, args.evaluate_every,
                                         checkpoint_path, args.fit_full_microbatch)
                    result.update(train_games=len(split["train"]["games"]), validation_games=len(split["validation"]["games"]),
                                  lr=options.lr, full_microbatch=args.fit_full_microbatch,
                                  parameters=sum(weight.numel() for weight in model.parameters()))
                elif args.mode == "fit":
                    model.cuda()
                    before = validation(model, heldout, options, options.seed)
                    validation_epochs = {}

                    def evaluate(epoch, _step, stats):
                        if stats["samples"] == args.train_rows:
                            model.eval()
                            validation_epochs[epoch] = validation(model, heldout, options, options.seed)
                            model.train()

                    started = perf_counter()
                    model, epochs = train(model, training, options, options.seed, lambda: None, report=evaluate)
                    torch.cuda.synchronize()
                    seconds = perf_counter() - started
                    result = dict(before=before, after=validation_epochs[args.epochs], validation_epochs=validation_epochs,
                                  epochs=epochs, fit_with_validation_seconds=seconds, initialization=args.initialization,
                                  batch_size=options.batch_size)
                elif args.mode == "ablate":
                    result = dict(validation=validation(model.cuda(), heldout, options, options.seed))
                elif args.mode == "speed":
                    backend = build_backend(model, args.output, name, size, slots, args.backend)
                    result = dict(repeats=[time_search(backend, size, slots, boards, settings, args.steps)
                                           for _ in range(args.repeats)])
                    del backend
                else:
                    backend, engine = gui_backend(model, args.checkpoint, args.output, name, size)
                    result = dict(engine=engine, repeats=[time_single(backend, size, boards, settings["shallow"])
                                                          for _ in range(args.repeats)])
                    if args.solo_game:
                        result["solo_game"] = time_solo_game(backend, size, settings)
                    del backend
                row = dict(size=size, variant=name, backend=backend_name, checkpoint=str(args.checkpoint),
                           seed=options.seed, **result)
                line = json.dumps(row)
                print(line, flush=True)
                report.write(line + "\n")
                report.flush()


if __name__ == "__main__":
    main()
