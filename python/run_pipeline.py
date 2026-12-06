"""Run and resume TensorRT self-play, training, and engine publication."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from importlib.util import find_spec
from itertools import count
import json
from pathlib import Path
from shutil import copytree
import sys
from time import monotonic

import torch

from pichess_model import PiChessNet, latest_generation, load_checkpoint, save_checkpoint
from pichess_onnx import export_checkpoint
from pichess_selfplay import save_wave, selfplay_games
from pichess_train import train
from pichess_training_config import CONFIG, MODEL_DEFAULTS, read_settings, validate_settings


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


def prepare_engine(stage, options):
    if not (stage / "model.plan").exists():
        from pichess_trt import build_engine

        build_engine(stage / "model.pt", stage / "model.onnx", stage / "model.plan",
                     options.max_batch, options.opt_batch, options.run_dir / "timing.cache")


def selected_architecture(options, previous=MODEL_DEFAULTS):
    return {key: getattr(options, key) or value for key, value in previous.items()}


def initial_generation(options):
    previous = latest_generation(options.run_dir)
    if previous is not None:
        if any(getattr(options, key) for key in MODEL_DEFAULTS):
            existing = load_checkpoint(previous / "model.pt").architecture
            if selected_architecture(options, existing) != existing:
                raise ValueError("要更改最新模型的大小，请使用「仅训练一代（跳过自对弈）」。")
        return previous
    stage = options.run_dir / ".stage-000000"
    stage.mkdir(exist_ok=True)
    if not (stage / "model.pt").exists():
        torch.manual_seed(options.seed)
        save_checkpoint(stage / "model.pt", PiChessNet(**selected_architecture(options)), 0)
    prepare_engine(stage, options)
    return stage.replace(options.run_dir / "gen-000000")


def run_generation(previous, options, stop):
    number = int(previous.name[4:]) + 1
    stage = options.run_dir / f".stage-{number:06d}"
    stage.mkdir(exist_ok=True)
    settings = {key: value for key, value in vars(options).items()
                if key not in ("run_dir", "rounds", "show_config", "stop_file", "train_only", "stream_loss")
                and key not in MODEL_DEFAULTS}
    settings_path = stage / "settings.json"
    if settings_path.exists():
        if json.loads(settings_path.read_text(encoding="utf-8")) != settings:
            raise RuntimeError(f"{stage.name} 尚未完成，请用原参数继续。参数见 {settings_path}")
    else:
        write_json(settings_path, settings)

    print(f"第 {number} 代，使用 {previous.name} 的 TensorRT 引擎", flush=True)
    totals, inference = collect_selfplay(previous, stage, number, options, stop)
    stop.check()
    if not totals["positions"]:
        raise RuntimeError("本代没有深搜样本，无法训练")

    train_checkpoint(previous, stage, number, options, stop, {"selfplay": totals, "inference": inference})
    stop.check()
    prepare_engine(stage, options)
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
    model = load_checkpoint(previous / "model.pt")
    architecture = selected_architecture(options, model.architecture)
    source = {"mode": "train_only", "parent": previous.name, "architecture": architecture}
    fields = ("replay_positions", "epochs", "batch_size", "lr", "weight_decay", "policy_weight",
              "soft_policy_weight", "value_weight", "soft_policy_temperature", "max_batch", "opt_batch", "seed")
    settings = {**source, **{key: getattr(options, key) for key in fields}}
    digest = sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]
    stage = options.run_dir / f".train-only-{number:06d}-{digest}"
    stage.mkdir(exist_ok=True)
    write_json(stage / "settings.json", settings)
    print(f"第 {number} 代，仅训练一代（跳过自对弈），来源 {previous.name}", flush=True)
    if not (stage / "model.pt").exists():
        paused = options.run_dir / f".stage-{number:06d}"
        for stats in sorted(paused.glob("wave-*/stats.json")):
            stop.check()
            wave = stats.parent
            destination = stage / wave.name
            if not wave.name[5:].isdigit() or not (wave / "samples.npz").is_file() or destination.exists():
                continue
            temporary = stage / ("." + wave.name + ".tmp")
            copytree(wave, temporary, dirs_exist_ok=True)
            temporary.rename(destination)
        if architecture != model.architecture:
            torch.manual_seed(options.seed + number)
            model = PiChessNet(**architecture)
            print(f"  新模型结构：{architecture}，以新权重开始训练", flush=True)
        train_checkpoint(previous, stage, number, options, stop, source, model)
    del model
    stop.check()
    if torch.cuda.is_available() and find_spec("tensorrt") is not None:
        prepare_engine(stage, options)
    elif not (stage / "model.onnx").is_file():
        export_checkpoint(stage / "model.pt")
    return publish_generation(stage, number, options.run_dir)


def replay_window(stage, run_dir, size, number):
    """Take the newest positions, trimming the oldest included shard to the exact cap."""
    generations = [stage, *sorted(run_dir.glob("gen-*"), reverse=True)]
    shards = []
    contributions = {}
    remaining = size
    for generation in generations:
        for stats in sorted(generation.glob("wave-*/stats.json"), reverse=True):
            if not stats.parent.name[5:].isdigit():
                continue
            positions = json.loads(stats.read_text(encoding="utf-8"))["positions"]
            take = min(positions, remaining)
            if take:
                shards.append((stats.with_name("samples.npz"), positions - take))
                key = f"gen-{number:06d}" if generation == stage else generation.name
                contributions[key] = contributions.get(key, 0) + take
                remaining -= take
            if not remaining:
                return shards, {"positions": size, "generations": contributions}
    return shards, {"positions": size - remaining, "generations": contributions}


def selfplay_backend(previous, options):
    from pichess_trt import TensorRTBackend, build_engine

    prepare_engine(previous, options)
    backend = TensorRTBackend(previous / "model.plan")
    if options.parallel <= backend.max_batch:
        return backend
    del backend
    directory = options.run_dir / ".engine-cache" / previous.name / f"{options.max_batch}-{options.opt_batch}"
    directory.mkdir(parents=True, exist_ok=True)
    if not (directory / "model.plan").exists():
        build_engine(previous / "model.pt", directory / "model.onnx", directory / "model.plan",
                     options.max_batch, options.opt_batch, options.run_dir / "timing.cache")
    return TensorRTBackend(directory / "model.plan")


def collect_selfplay(previous, stage, number, options, stop):
    totals = dict(black_win=0, white_win=0, draw=0, positions=0)
    saved = set()
    wave = 0

    def account(stats, index):
        ids = stats.get("game_ids")
        if ids is None:
            start = (index - 1) * options.parallel + 1
            games = stats["black_win"] + stats["white_win"] + stats["draw"]
            ids = range(start, start + games)
        if any(game in saved or game < 1 or (options.games and game > options.games) for game in ids) or len(set(ids)) != len(ids):
            raise RuntimeError(f"第 {index} 批棋谱存在重复或超预算的对局编号")
        saved.update(ids)
        for key in totals:
            totals[key] += stats[key]
        limit = f"/{options.positions}" if options.positions else ""
        print(f"  棋谱已保存 {len(saved)} 局，累计深搜局面 {totals['positions']}{limit}", flush=True)

    for folder in sorted(stage.glob("wave-*/stats.json")):
        if not folder.parent.name[5:].isdigit():
            continue
        index = int(folder.parent.name[5:])
        wave = max(index, wave)
        account(json.loads(folder.read_text(encoding="utf-8")), index)
    inference_path = stage / "inference.json"
    if ((options.positions and totals["positions"] >= options.positions) or
            (options.games and len(saved) >= options.games)):
        inference = json.loads(inference_path.read_text(encoding="utf-8")) if inference_path.exists() else {}
        return totals, inference

    previous_ids = saved.copy()
    ids = (game for game in (range(1, options.games + 1) if options.games else count(1)) if game not in previous_ids)
    remaining = options.positions - totals["positions"] if options.positions else 0
    backend = selfplay_backend(previous, options)
    seed = (options.seed + number * 100_003) % 2**32
    pending = deque()
    save_size = min(128, options.parallel)
    inference = {}
    with ThreadPoolExecutor(max_workers=1) as writer:
        def flush(batch):
            nonlocal wave
            wave += 1
            folder = stage / f"wave-{wave:05d}"
            pending.append((writer.submit(save_wave, folder, batch, number, wave), wave))
            if len(pending) > 2:
                future, index = pending.popleft()
                account(future.result(), index)

        batch = []
        for game in selfplay_games(backend, ids, options.parallel, options.shallow, options.deep, seed, inference,
                                   options.opening_moves, remaining, options.deep_probability, stop):
            batch.append(game)
            if len(batch) == save_size:
                flush(batch)
                batch = []
            while pending and pending[0][0].done():
                future, index = pending.popleft()
                account(future.result(), index)
        if batch:
            flush(batch)
        while pending:
            future, index = pending.popleft()
            account(future.result(), index)
    write_json(inference_path, inference)
    if inference["batches"]:
        overall = inference["positions"] / inference["batches"]
        queued = inference["queued_positions"] / max(1, inference["queued_batches"])
        print(f"  推理峰值批量 {inference['peak_batch']}，平均批量 {overall:.1f}，"
              f"有待开对局时平均批量 {queued:.1f}，补位 {inference['refills']} 次", flush=True)
    return totals, inference


def parse_args():
    parser = argparse.ArgumentParser(description="pi 子棋 TensorRT 自对弈训练")
    parser.add_argument("--config", type=Path, default=CONFIG, help="训练参数 TOML")
    parser.add_argument("--show-config", action="store_true", help="打印生效的参数")
    parser.add_argument("--train-only", action="store_true", help="仅训练一代（跳过自对弈），发布为最新一代")
    parser.add_argument("--stream-loss", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--stop-file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--run-dir", type=Path, help="模型、棋谱和训练指标目录")
    parser.add_argument("--rounds", type=int, help="本次运行代数，0 表示持续运行")
    parser.add_argument("--positions", type=int, help="每代深搜局面目标，0 表示关闭")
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
    if not options.train_only and not torch.cuda.is_available():
        raise RuntimeError("自对弈和引擎编译需要支持 CUDA 的 NVIDIA GPU")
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
