"""Run and resume self-play, training, and checkpoint publication."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

import torch

from pichess_model import (
    MODEL_VERSION, LegacyCheckpointError, PiChessNet, SelfplayTorchBackend, latest_generation, load_checkpoint,
    save_checkpoint,
)
from pichess_replay import read_wave_stats, reuse_wave_archive, wave_files
from pichess_selfplay import SizeHistory, position_groups, save_wave, selfplay_games, selfplay_groups
from pichess_train import train
from pichess_training_config import (
    CONFIG, MODEL_DEFAULTS, SELFPLAY_BACKENDS, parse_board_sizes, parse_board_size_weights,
    position_goal, read_settings, size_batch_limit, validate_settings,
)


class TrainingStopped(Exception):
    pass


class StopSignal:
    def __init__(self, path):
        self.path = path
        self.next_poll = 0.0
        self.requested = False

    def __call__(self):
        now = monotonic()
        if self.path is not None and now >= self.next_poll and not self.requested:
            self.requested = self.path.exists()
            self.next_poll = now + 0.5
        return self.requested

    def check(self):
        if self():
            raise TrainingStopped


@contextmanager
def pipeline_lock(run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "pipeline.lock").open("a+b") as lock:
        if sys.platform == "win32":
            import msvcrt

            lock.seek(0)
            acquire = lambda: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            release = lambda: msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            acquire = lambda: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            release = lambda: fcntl.flock(lock, fcntl.LOCK_UN)
        try:
            acquire()
        except OSError as error:
            raise RuntimeError(f"已有训练流水线在写入 {run_dir}") from error
        try:
            yield
        finally:
            release()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def prepare_engine(generation, board_size, options):
    from pichess_trt import build_engine

    directory = generation / f"size-{board_size}"
    directory.mkdir(exist_ok=True)
    path = directory / "model.plan"
    onnx = directory / "model.onnx"
    profile = directory / "profile.json"
    batches = {
        "max_batch": size_batch_limit(options.max_batch, board_size),
        "opt_batch": size_batch_limit(options.opt_batch, board_size),
    }
    if (not path.is_file() or not onnx.is_file() or not profile.is_file()
            or json.loads(profile.read_text(encoding="utf-8")) != batches):
        build_engine(
            generation / "model.pt", onnx, path, **batches, board_size=board_size,
            timing_path=options.run_dir / f"timing-{board_size}.cache",
        )
        write_json(profile, batches)
    return path


def selected_architecture(options, previous=MODEL_DEFAULTS):
    return {key: getattr(options, key) or value for key, value in previous.items()}


def initial_generation(options):
    previous = latest_generation(options.run_dir)
    if previous is not None:
        existing = load_checkpoint(previous / "model.pt").architecture
        if selected_architecture(options, existing) != existing:
            raise ValueError("要更改最新模型的大小，请使用「仅训练一代（跳过自对弈）」。")
        return previous
    stage = options.run_dir / ".stage-000000"
    stage.mkdir(exist_ok=True)
    if not (stage / "model.pt").exists():
        torch.manual_seed(options.seed)
        save_checkpoint(stage / "model.pt", PiChessNet(**selected_architecture(options)), 0)
    return stage.replace(options.run_dir / "gen-000000")


def run_generation(previous, options, stop):
    number = int(previous.name[4:]) + 1
    stage = options.run_dir / f".stage-{number:06d}"
    stage.mkdir(exist_ok=True)
    settings = {key: value for key, value in vars(options).items()
                if key not in ("run_dir", "rounds", "show_config", "stop_file", "train_only", "stream_loss",
                               "selfplay_backend")
                and key not in MODEL_DEFAULTS}
    if not options.board_size_weights:
        # Keep the saved settings format compatible with existing uniform-sampling runs.
        del settings["board_size_weights"]
    settings_path = stage / "settings.json"
    if settings_path.exists():
        saved_settings = json.loads(settings_path.read_text(encoding="utf-8"))
        # A position target only decides when to publish the completed games.
        if {**saved_settings, "positions": settings["positions"]} != settings:
            raise RuntimeError(f"{stage.name} 尚未完成，请用原参数继续。参数见 {settings_path}")
    else:
        saved_settings = None
    if saved_settings != settings:
        write_json(settings_path, settings)

    backend = "PyTorch CUDA FP16" if options.selfplay_backend == "torch" else "TensorRT"
    print(f"第 {number} 代，使用 {previous.name} · {backend} 自对弈", flush=True)
    totals, inference = collect_selfplay(previous, stage, number, options, stop)
    stop.check()
    if not totals["positions"]:
        raise RuntimeError("本代没有深搜样本，无法训练")

    train_checkpoint(previous, stage, number, options, stop, {"selfplay": totals, "inference": inference})
    stop.check()
    return publish_generation(stage, number, options.run_dir)


def publish_generation(stage, number, run_dir):
    path = stage.rename(run_dir / f"gen-{number:06d}")
    print(f"第 {number} 代已发布：{path}", flush=True)
    return path


def train_checkpoint(previous, stage, number, options, stop, metadata, model=None):
    checkpoint = stage / "model.pt"
    if checkpoint.exists():
        return
    shards, replay = replay_window(stage, options.run_dir, options.replay_positions, number)
    if not shards:
        raise RuntimeError("输出目录中没有已保存的深搜局面，无法训练。")
    print(f"  训练窗口 {replay['positions']} 个局面，来自 {len(replay['generations'])} 代", flush=True)
    if model is None:
        model = load_checkpoint(previous / "model.pt")
    architecture = model.architecture
    with (stage / "loss.jsonl").open("w", encoding="utf-8") as log:
        def report(epoch, step, stats):
            data = dict(generation=number, epoch=epoch, epochs=options.epochs, step=step, **stats)
            line = json.dumps(data, allow_nan=False)
            log.write(line + "\n")
            log.flush()
            if options.stream_loss:
                print("LOSS " + line, flush=True)

        model, metrics = train(model, shards, options, options.seed + number, stop.check, report)
    write_json(stage / "metrics.json", {**metadata, "architecture": architecture,
                                        "replay": replay, "training": metrics})
    save_checkpoint(checkpoint, model, number)


def run_training_only(previous, options, stop):
    if previous is None:
        raise RuntimeError("请在已有棋谱和已发布模型的输出目录运行仅训练模式。")
    number = int(previous.name[4:]) + 1
    try:
        model = load_checkpoint(previous / "model.pt")
    except LegacyCheckpointError:
        model = None
        print("  检测到旧版模型，保留棋谱并从新权重开始训练。", flush=True)
    architecture = selected_architecture(options, model.architecture if model is not None else MODEL_DEFAULTS)
    source = {"mode": "train_only", "parent": previous.name, "architecture": architecture}
    fields = ("replay_positions", "epochs", "batch_size", "lr", "weight_decay", "policy_weight",
              "soft_policy_weight", "value_weight", "soft_policy_temperature", "max_batch", "opt_batch", "board_sizes", "seed")
    settings = {**source, "model_version": MODEL_VERSION, **{key: getattr(options, key) for key in fields}}
    digest = sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]
    stage = options.run_dir / f".train-only-{number:06d}-{digest}"
    stage.mkdir(exist_ok=True)
    write_json(stage / "settings.json", settings)
    print(f"第 {number} 代，仅训练一代（跳过自对弈），来源 {previous.name}", flush=True)
    if not (stage / "model.pt").exists():
        paused = options.run_dir / f".stage-{number:06d}"
        for wave in wave_files(paused):
            stop.check()
            destination = stage / wave.name
            if not destination.exists():
                reuse_wave_archive(wave, destination)
        if model is None or architecture != model.architecture:
            torch.manual_seed(options.seed + number)
            model = PiChessNet(**architecture)
            print(f"  新模型结构：{architecture}，以新权重开始训练", flush=True)
        train_checkpoint(previous, stage, number, options, stop, source, model)
    del model
    stop.check()
    return publish_generation(stage, number, options.run_dir)


def replay_window(stage, run_dir, size, number):
    """Take the newest positions, trimming the oldest included shard to the exact cap."""
    generations = [stage, *sorted(run_dir.glob("gen-*"), reverse=True)]
    shards = []
    contributions = {}
    remaining = size
    for generation in generations:
        for wave in wave_files(generation, newest_first=True):
            positions = read_wave_stats(wave)["positions"]
            take = min(positions, remaining)
            if take:
                shards.append((wave, positions - take))
                key = f"gen-{number:06d}" if generation == stage else generation.name
                contributions[key] = contributions.get(key, 0) + take
                remaining -= take
            if not remaining:
                return shards, {"positions": size, "generations": contributions}
    return shards, {"positions": size - remaining, "generations": contributions}


def rotation_history(run_dir, number):
    """Cache only published generations. A paused stage is accounted from its own waves."""
    generations = sorted((g for g in run_dir.glob("gen-*")
                          if g.name[4:].isdigit() and int(g.name[4:]) < number), reverse=True)
    history = {}
    pending = []
    for generation in generations:
        snapshot = generation / "rotation-history.json"
        if snapshot.is_file():
            history = {int(n): SizeHistory(**stats) for n, stats in
                       json.loads(snapshot.read_text(encoding="utf-8")).items()}
            break
        pending.append(generation)
    for generation in reversed(pending):
        for wave in wave_files(generation):
            stats = read_wave_stats(wave)
            history.setdefault(stats["board_size"], SizeHistory()).add(stats)
    if pending:
        write_json(pending[0] / "rotation-history.json", {n: vars(stats) for n, stats in history.items()})
    return history


def collect_selfplay(previous, stage, number, options, stop):
    totals = dict(black_win=0, white_win=0, draw=0, positions=0)
    saved = set()
    wave = 0
    goal = position_goal(options.positions, options.games, options.parallel, options.board_sizes)
    history = {} if options.games else rotation_history(options.run_dir, number)
    for size in options.board_sizes:
        history.setdefault(size, SizeHistory())

    def account(stats, index):
        ids = stats["game_ids"]
        if (len(set(ids)) != len(ids)
                or any(game in saved or game < 1 or (options.games and game > options.games) for game in ids)):
            raise RuntimeError(f"第 {index} 批棋谱存在重复或超预算的对局编号")
        saved.update(ids)
        for key in totals:
            totals[key] += stats[key]
        limit = f"/{goal}" if goal else ""
        size = stats["board_size"]
        history[size].add(stats)
        print(f"  {size}×{size} 棋谱已保存，累计 {len(saved)} 局、"
              f"{totals['positions']}{limit} 个深搜局面", flush=True)

    def save(batch):
        nonlocal wave, wave_start
        wave += 1
        path = stage / f"wave-{wave:05d}.zip"
        elapsed = monotonic() - wave_start
        account(save_wave(path, batch, number, wave, selfplay_seconds=elapsed), wave)
        wave_start = monotonic()

    def reached_target():
        return ((goal and totals["positions"] >= goal)
                or (options.games and len(saved) >= options.games))

    for path in wave_files(stage):
        wave = int(path.stem[5:])
        account(read_wave_stats(path), wave)
    inference_path = stage / "inference.json"
    inference = json.loads(inference_path.read_text(encoding="utf-8")) if inference_path.exists() else {}
    if reached_target():
        return totals, inference

    seed = (options.seed + number * 100_003) % 2**32
    if options.games:
        ids = (i for i in range(1, options.games + 1) if i not in saved)
        groups = selfplay_groups(ids, options.board_sizes, options.board_size_weights, options.parallel, seed)
    else:
        groups = position_groups(options.board_sizes, options.board_size_weights, options.parallel,
                                 seed, saved, history, goal)
    torch_backend = None
    trt_failed_sizes = set()

    for size, group, capacity in groups:
        if stop() or reached_target():
            break
        backend = None
        if options.selfplay_backend == "tensorrt" and size not in trt_failed_sizes:
            try:
                from pichess_trt import TensorRTBackend

                plan = prepare_engine(previous, size, options)
                if stop():
                    break
                backend = TensorRTBackend(plan, board_size=size)
                capacity = min(capacity, backend.max_batch)
            except (ImportError, OSError, RuntimeError, ValueError, AssertionError) as error:
                trt_failed_sizes.add(size)
                print(f"  {size}×{size} TensorRT 引擎不可用，本代该尺寸改用 PyTorch CUDA：{error}", flush=True)
        if stop():
            break
        if backend is None:
            if torch_backend is None:
                torch_backend = SelfplayTorchBackend(previous / "model.pt")
            backend = torch_backend
        remaining = goal - totals["positions"] if goal else 0
        if remaining and not options.games:
            # Even a one-position diagnostic run should only open one game.
            group = group[:remaining]
            capacity = min(capacity, len(group))
        group_stats = {}
        batch = []
        print(f"  {size}×{size} 自对弈，{len(group)} 局待开，并行 {capacity}", flush=True)
        wave_start = monotonic()
        group_start = wave_start
        for game in selfplay_games(
            backend, group, size, capacity, options.shallow, options.deep, seed, group_stats,
            options.opening_moves, remaining, options.deep_probability, stop,
        ):
            batch.append(game)
            if len(batch) == min(128, capacity):
                save(batch)
                batch = []
        if batch:
            save(batch)
        elapsed = monotonic() - group_start
        games = group_stats["finished_games"]
        if games and elapsed:
            samples = group_stats["completed_positions"]
            average = group_stats["positions"] / max(1, group_stats["batches"])
            print(f"  {size}×{size} 本组 {games} 局，每局 {samples / games:.1f} 个深搜局面，"
                  f"每分钟 {60 * samples / elapsed:.0f} 个，平均推理批量 {average:.1f}", flush=True)
        del backend
        size_stats = inference.setdefault(str(size), {"peak_batch": 0})
        size_stats["peak_batch"] = max(size_stats["peak_batch"], group_stats["peak_batch"])
        for key in ("batches", "positions", "refills", "finished_games", "completed_positions"):
            size_stats[key] = size_stats.get(key, 0) + group_stats[key]
        write_json(inference_path, inference)
    return totals, inference


def parse_args():
    parser = argparse.ArgumentParser(description="可变棋盘 π 子棋自对弈训练")
    parser.add_argument("--config", type=Path, default=CONFIG, help="训练参数 TOML")
    parser.add_argument("--show-config", action="store_true", help="打印生效的参数")
    parser.add_argument("--train-only", action="store_true", help="仅训练一代（跳过自对弈），发布为最新一代")
    parser.add_argument("--stream-loss", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--stop-file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--run-dir", type=Path, help="模型、棋谱和训练指标目录")
    parser.add_argument("--selfplay-backend", choices=SELFPLAY_BACKENDS,
                        help="自对弈使用 PyTorch CUDA（torch）或 TensorRT（tensorrt）")
    parser.add_argument("--board-sizes", type=parse_board_sizes, help="可选棋盘边长，逗号分隔")
    parser.add_argument("--board-size-weights", type=parse_board_size_weights,
                        help="按边长顺序设置相对采样权重，逗号分隔")
    parser.add_argument("--rounds", type=int, help="本次运行代数，0 表示持续运行")
    parser.add_argument("--positions", type=int, help="每代深搜局面软目标，0 表示按局数或并行规模自动决定")
    parser.add_argument("--replay-positions", type=int, help="滑窗最新局面数")
    parser.add_argument("--games", type=int, help="每代可选的开局上限，0 表示关闭")
    parser.add_argument("--parallel", type=int, help="自对弈并行槽位")
    parser.add_argument("--shallow", type=int, help="浅搜模拟次数")
    parser.add_argument("--deep", type=int, help="深搜模拟次数")
    parser.add_argument("--deep-probability", type=float, help="选择深搜的概率")
    parser.add_argument("--opening-moves", type=int, help="开局按访问分布采样的手数")
    parser.add_argument("--epochs", type=int, help="每次训练迭代轮数")
    parser.add_argument("--batch-size", type=int, help="训练批量")
    parser.add_argument("--lr", type=float, help="学习率")
    parser.add_argument("--weight-decay", type=float, help="权重衰减")
    parser.add_argument("--policy-weight", type=float)
    parser.add_argument("--soft-policy-weight", type=float)
    parser.add_argument("--value-weight", type=float)
    parser.add_argument("--soft-policy-temperature", type=float)
    parser.add_argument("--max-batch", type=int, help="TensorRT 最大推理批量")
    parser.add_argument("--opt-batch", type=int, help="TensorRT 优化批量，默认等于并行局数")
    parser.add_argument("--seed", type=int, help="随机种子")
    for key in MODEL_DEFAULTS:
        parser.add_argument("--" + key.replace("_", "-"), type=int, help="0 表示沿用最新一代模型的结构")
    options = parser.parse_args()
    try:
        settings = read_settings(options.config)
        if options.board_sizes is not None and options.board_size_weights is None:
            settings["board_size_weights"] = []
        for key in settings:
            override = getattr(options, key)
            if override is not None:
                settings[key] = str(override) if key == "run_dir" else override
        validate_settings(settings, train_only=options.train_only)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    vars(options).update(settings)
    del options.config
    options.run_dir = Path(options.run_dir).resolve()
    if not options.opt_batch:
        options.opt_batch = options.parallel
    return options


def main():
    options = parse_args()
    if options.show_config:
        print(json.dumps({key: value for key, value in vars(options).items()
                          if key not in ("show_config", "stop_file", "stream_loss")},
                         ensure_ascii=False, indent=2, default=str))
        return
    if (not options.train_only or options.selfplay_backend == "tensorrt") and not torch.cuda.is_available():
        raise RuntimeError("CUDA 自对弈和 TensorRT 引擎编译需要支持 CUDA 的 NVIDIA GPU")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    stop = StopSignal(options.stop_file)
    try:
        with pipeline_lock(options.run_dir):
            stop.check()
            if options.train_only:
                run_training_only(latest_generation(options.run_dir), options, stop)
                return
            previous = initial_generation(options)
            completed = 0
            while not options.rounds or completed < options.rounds:
                stop.check()
                previous = run_generation(previous, options, stop)
                completed += 1
    except TrainingStopped:
        print("训练已停止。已保存的棋谱和模型可用相同参数继续。", flush=True)


if __name__ == "__main__":
    main()
