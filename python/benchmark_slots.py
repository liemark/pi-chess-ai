"""Measure native MCTS + TensorRT throughput on saved pi chess positions."""

import argparse
import ctypes as C
import json
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import numpy as np
import torch

from pichess_game import Board
from pichess_model import RUN_DIR, latest_generation
from pichess_replay import wave_files
from pichess_search import SearchBatch
from pichess_trt import TensorRTBackend


def saved_positions(folder):
    positions = []
    for path in wave_files(folder):
        with np.load(path, allow_pickle=False) as data:
            positions.extend(Board.from_buffer_copy(row) for row in data["boards"].reshape(-1, C.sizeof(Board)))
    random = np.random.default_rng(200)
    random.shuffle(positions)
    return positions


def monitor(stop, readings):
    import psutil
    import pynvml

    pynvml.nvmlInit()
    device = pynvml.nvmlDeviceGetHandleByIndex(0)
    process = psutil.Process()
    try:
        while not stop.is_set():
            readings.append((pynvml.nvmlDeviceGetPowerUsage(device) / 1000,
                             pynvml.nvmlDeviceGetMemoryInfo(device).used / 2**20,
                             process.memory_info().rss / 2**20))
            stop.wait(0.08)
    finally:
        pynvml.nvmlShutdown()


def measure(model, positions, slots, warmup, steps, preheat):
    torch.cuda.empty_cache()
    with SearchBatch(slots, seed=200) as search:
        if preheat:
            start = perf_counter()
            while perf_counter() - start < preheat:
                for index in range(slots):
                    search.start(index, positions[index % len(positions)], 128, noise=True)
                for _ in range(128):
                    search.step(model)
        for index in range(slots):
            search.start(index, positions[index % len(positions)], warmup + steps, noise=True)
        for _ in range(warmup):
            search.step(model)
        readings = []
        stop = Event()
        monitor_thread = Thread(target=monitor, args=(stop, readings))
        monitor_thread.start()
        start = perf_counter()
        try:
            requests = sum(search.step(model) for _ in range(steps))
            seconds = perf_counter() - start
        finally:
            stop.set()
            monitor_thread.join()
    power, memory, ram = np.array(readings).T
    rate = requests / seconds
    return {"slots": slots, "requests": requests, "seconds": round(seconds, 3),
            "positions_per_second": round(rate), "positions_per_joule": round(rate / power.mean(), 1),
            "watts": round(power.mean()), "gpu_mib_peak": round(memory.max()), "process_mib_peak": round(ram.max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("--samples", type=Path, default=latest_generation(RUN_DIR, trained_only=True))
    parser.add_argument("--slots", nargs="+", type=int, default=[64, 128, 256, 384, 512, 768, 1024])
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--preheat", type=float, default=0, help="每档计时前预热秒数")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = TensorRTBackend(args.engine)
    positions = saved_positions(args.samples)
    if (not positions or args.steps < 1 or args.preheat < 0 or args.repeats < 1
            or min(args.slots) < 1 or max(args.slots) > model.max_batch):
        parser.error("棋谱为空、步数无效或槽位超出引擎范围")
    results = []
    for iteration in range(args.repeats):
        for slots in (args.slots if iteration % 2 == 0 else reversed(args.slots)):
            result = measure(model, positions, slots, 40, args.steps, args.preheat)
            results.append(result)
            print(json.dumps(result), flush=True)
    if args.output:
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
