"""Shared TOML settings for the command line and the training window."""

import json
import math
from pathlib import Path
import tomllib

from pichess_game import DEFAULT_BOARD_SIZE, validate_board_size


PROJECT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT / "training.toml"
SELFPLAY_BACKENDS = ("torch", "tensorrt")
MODEL_DEFAULTS = {"num_layers": 4, "num_filters": 128, "num_heads": 4, "n_streams": 2}
FIELDS = {
    "run_dir": str, "selfplay_backend": str, "board_sizes": list, "board_size_weights": list,
    "rounds": int, "positions": int, "replay_positions": int, "games": int,
    "parallel": int, "shallow": int, "deep": int, "deep_probability": float, "opening_moves": int,
    "epochs": int, "batch_size": int, "lr": float, "weight_decay": float, "policy_weight": float,
    "soft_policy_weight": float, "value_weight": float, "soft_policy_temperature": float,
    "max_batch": int, "opt_batch": int, "seed": int,
    **dict.fromkeys(MODEL_DEFAULTS, int),
}


def size_batch_limit(limit, board_size, *, training=False):
    # Activations and MCTS trees also consume memory. Size batches by board cells.
    reference = DEFAULT_BOARD_SIZE if training else 13
    count = max(1, limit * reference**2 // max(reference, board_size)**2)
    return count if count == limit or count < 16 else count // 16 * 16


def position_goal(positions, games, parallel, sizes):
    return positions if positions or games else 8 * parallel * len(sizes)


def parse_board_sizes(text):
    return [int(item.strip()) for item in text.split(",")]


def parse_board_size_weights(text):
    return [int(item.strip()) for item in text.split(",")] if text.strip() else []


def read_settings(path=CONFIG):
    path = Path(path).resolve()
    settings = {"selfplay_backend": "torch", "board_size_weights": [], **dict.fromkeys(MODEL_DEFAULTS, 0),
                **tomllib.loads(CONFIG.read_text(encoding="utf-8"))}
    if path != CONFIG:
        overrides = tomllib.loads(path.read_text(encoding="utf-8"))
        if "run_dir" not in overrides and isinstance(settings.get("run_dir"), str):
            settings["run_dir"] = str((CONFIG.parent / settings["run_dir"]).resolve())
        if "board_sizes" in overrides and "board_size_weights" not in overrides:
            settings["board_size_weights"] = []
        settings.update(overrides)
    unknown = settings.keys() - FIELDS.keys()
    missing = FIELDS.keys() - settings.keys()
    if unknown or missing:
        raise ValueError(f"配置键有误。未知：{', '.join(sorted(unknown)) or '无'}。缺少：{', '.join(sorted(missing)) or '无'}。")
    if isinstance(settings["run_dir"], str) and settings["run_dir"].strip():
        settings["run_dir"] = str((path.parent / settings["run_dir"]).resolve())
    return settings


def validate_settings(settings, *, train_only=False):
    for key, datatype in FIELDS.items():
        value = settings[key]
        valid_types = (int, float) if datatype is float else (datatype,)
        if type(value) not in valid_types or (datatype is float and not math.isfinite(value)):
            raise ValueError(f"{key} 需要 {datatype.__name__} 类型")
    sizes = settings["board_sizes"]
    if not sizes:
        raise ValueError("至少选择一种棋盘边长")
    for size in sizes:
        validate_board_size(size)
    if len(set(sizes)) != len(sizes):
        raise ValueError("棋盘边长不能重复")
    size_weights = settings["board_size_weights"]
    if size_weights and (len(size_weights) != len(sizes)
                         or any(type(weight) is not int or weight <= 0 for weight in size_weights)):
        raise ValueError("棋盘权重须与边长一一对应，且每项为正整数。留空时等概率抽取。")
    if not settings["run_dir"].strip():
        raise ValueError("请选择训练输出目录")
    if not (0 <= settings["rounds"] and settings["games"] >= 0 and settings["positions"] >= 0
            and settings["replay_positions"] > 0):
        raise ValueError("训练代数和预算必须为非负数，滑窗必须大于零。")
    backend = settings["selfplay_backend"]
    if backend not in SELFPLAY_BACKENDS:
        raise ValueError("自对弈后端须为 torch 或 tensorrt。")
    if settings["parallel"] < 1:
        raise ValueError("并行槽位须为正整数。")
    if backend == "tensorrt" and not (settings["parallel"] <= settings["max_batch"]
                                      and 0 <= settings["opt_batch"] <= settings["max_batch"]):
        raise ValueError("并行槽位和 TensorRT 优化批量必须在最大批量范围内。")
    if not (1 <= settings["shallow"] <= settings["deep"] and 0 < settings["deep_probability"] <= 1
            and settings["opening_moves"] >= 0):
        raise ValueError("搜索预算须满足 1 ≤ 浅搜 ≤ 深搜，深搜概率范围是 (0, 1]。")
    if not (settings["epochs"] > 0 and settings["batch_size"] > 0 and settings["lr"] > 0
            and settings["weight_decay"] >= 0 and 0 <= settings["seed"] < 2**32):
        raise ValueError("训练轮数、批量和学习率必须为正，权重衰减须非负，随机种子须在 32 位范围内。")
    weights = [settings[key] for key in ("policy_weight", "soft_policy_weight", "value_weight")]
    if min(weights) < 0 or sum(weights) == 0 or settings["soft_policy_temperature"] <= 0:
        raise ValueError("损失权重须非负且至少一项为正，软策略温度须大于零。")
    if any(settings[key] < 0 for key in MODEL_DEFAULTS):
        raise ValueError("模型尺寸须为非负整数。0 表示沿用上一代。")
    width, heads = settings["num_filters"], settings["num_heads"]
    if width and heads and width % (2 * heads):
        raise ValueError("模型宽度须为注意力头数的两倍的整数倍。")


def save_settings(path, settings, *, train_only=False):
    validate_settings(settings, train_only=train_only)
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    contents = ["# pi 子棋训练设置，也可以在训练窗口中编辑。", ""]
    contents.extend(f"{key} = {json.dumps(settings[key], ensure_ascii=False)}" for key in FIELDS)
    temporary.write_text("\n".join(contents) + "\n", encoding="utf-8")
    temporary.replace(path)
