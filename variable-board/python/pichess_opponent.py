from pathlib import Path
import sys

import torch

from pichess_model import SelfplayTorchBackend, TorchBackend, encode_boards, exported_model_dir, latest_generation
from pichess_search import search_position
from pichess_training_config import read_settings


class ModelOpponent:
    def __init__(self, run_dir=None):
        self.run_dir = run_dir
        self.source = None
        self.key = None
        self.backend = None
        self.prefetched_search = None
        self.name = ""

    def _prepare(self, source, backend, onnx_threads, board_size):
        if source == "auto":
            run_dir = self.run_dir or Path(read_settings()["run_dir"])
            source = latest_generation(run_dir, trained_only=True) or "random"
        key = (source, backend, onnx_threads, board_size)
        if key != self.key:
            self._load(source, backend, onnx_threads, board_size)
            self.prefetched_search = None
            if isinstance(self.backend, TorchBackend) and self.backend.device.type == "cuda":
                from pichess_gui_search import PrefetchedSearch

                self.prefetched_search = PrefetchedSearch.create(self.backend, board_size)
            self.key = key

    def _search(self, board, simulations, cancel):
        if self.prefetched_search is not None:
            return self.prefetched_search.search(board, simulations, cancel)
        return search_position(board, self.backend, simulations, cancel)

    def analyse(self, board, source, simulations, cancel, backend="auto", onnx_threads=2):
        self._prepare(source, backend, onnx_threads, board.size)
        return self._search(board, simulations, cancel), self.name

    def choose(self, board, source, simulations, cancel=None, backend="auto", onnx_threads=2):
        self._prepare(source, backend, onnx_threads, board.size)
        if cancel is not None and cancel.is_set():
            return None, self.name
        if self.source == "random":
            logits = self.backend(encode_boards([board]))[0]
            legal = torch.tensor(list(board.legal_mask()), dtype=torch.bool)
            probabilities = logits[0].masked_fill(~legal, -torch.inf).softmax(dim=0)
            action = torch.multinomial(probabilities, 1).item()
        else:
            result = self._search(board, simulations, cancel)
            action = result.recommendation if result is not None else None
        return action, self.name

    def _load(self, source, preferred, onnx_threads, board_size):
        if source == "random":
            backend, name = TorchBackend(), "随机初始化策略网络 · 未训练"
        else:
            path = Path(source)
            if path.is_dir():
                backend, engine = self._generation_backend(path, preferred, onnx_threads, board_size)
                name = f"第 {int(path.name[4:])} 代 · {engine}"
            elif path.suffix.lower() == ".onnx":
                backend, name = self._onnx(path, onnx_threads, board_size), f"{path.name} · CPU ONNX"
            elif path.suffix.lower() == ".plan":
                backend, name = self._tensorrt(path, board_size), f"{path.name} · TensorRT"
            elif path.suffix.lower() in (".pt", ".pth"):
                backend, name = SelfplayTorchBackend(path, cuda_dtype=torch.float32), f"{path.name} · PyTorch"
            else:
                raise ValueError(f"请选择 .onnx、.plan、.pt 或 .pth 模型：{path}")
        self.source, self.backend, self.name = source, backend, name

    @staticmethod
    def _onnx(path, threads, board_size):
        from pichess_onnx import OnnxBackend

        return OnnxBackend(path, threads, board_size=board_size)

    @staticmethod
    def _tensorrt(path, board_size):
        if not torch.cuda.is_available():
            raise RuntimeError("TensorRT 引擎需要支持 CUDA 的 NVIDIA GPU")
        from pichess_trt import TensorRTBackend

        return TensorRTBackend(path, board_size=board_size)

    def _generation_backend(self, path, preferred, threads, board_size):
        models = exported_model_dir(path, board_size)
        choices = {
            "onnx": ("CPU ONNX", lambda: self._onnx(models / "model.onnx", threads, board_size)),
            "trt": ("TensorRT", lambda: self._tensorrt(models / "model.plan", board_size)),
            "torch": ("PyTorch", lambda: SelfplayTorchBackend(path / "model.pt", cuda_dtype=torch.float32)),
        }
        if preferred != "auto":
            name, load = choices[preferred]
            suffix = {"onnx": ".onnx", "trt": ".plan"}.get(preferred)
            if suffix and not (models / ("model" + suffix)).is_file():
                raise ValueError(f"最新一代没有 {board_size}×{board_size} 的 {name} 文件")
            return load(), name
        for key, suffix in (("onnx", ".onnx"), ("trt", ".plan")):
            if (models / ("model" + suffix)).is_file() and (key != "trt" or torch.cuda.is_available()):
                name, load = choices[key]
                try:
                    return load(), name
                except (ImportError, OSError, RuntimeError, ValueError) as error:
                    print(f"{name} 加载失败：{error}", file=sys.stderr)
        return choices["torch"][1](), "PyTorch"
