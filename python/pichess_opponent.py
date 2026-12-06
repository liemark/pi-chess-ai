from pathlib import Path
import sys

import torch

from pichess_model import RUN_DIR, TorchBackend, encode_boards, latest_generation
from pichess_search import search_position


class ModelOpponent:
    def __init__(self):
        self.source = None
        self.key = None
        self.backend = None
        self.name = ""

    def _prepare(self, source, backend, onnx_threads):
        if source == "auto":
            source = latest_generation(RUN_DIR, trained_only=True) or "random"
        key = (source, backend, onnx_threads)
        if key != self.key:
            self._load(source, backend, onnx_threads)
            self.key = key

    def analyse(self, board, source, simulations, cancel, backend="auto", onnx_threads=2):
        self._prepare(source, backend, onnx_threads)
        return search_position(board, self.backend, simulations, cancel), self.name

    def choose(self, board, source, simulations, cancel=None, backend="auto", onnx_threads=2):
        self._prepare(source, backend, onnx_threads)
        if cancel is not None and cancel.is_set():
            return None, self.name
        if self.source == "random":
            logits, _, _ = self.backend(encode_boards([board]))
            legal = torch.tensor(list(board.legal_mask()), dtype=torch.bool)
            probabilities = logits[0].masked_fill(~legal, -torch.inf).softmax(dim=0)
            action = torch.multinomial(probabilities, 1).item()
        else:
            result = search_position(board, self.backend, simulations, cancel)
            action = result.recommendation if result is not None else None
        return action, self.name

    def _load(self, source, preferred, onnx_threads):
        if source == "random":
            backend, name = TorchBackend(), "随机初始化策略网络 · 未训练"
        else:
            path = Path(source)
            if path.is_dir():
                backend, engine = self._generation_backend(path, preferred, onnx_threads)
                name = f"第 {int(path.name[4:])} 代 · {engine}"
            elif path.suffix.lower() == ".onnx":
                backend, name = self._onnx(path, onnx_threads), f"{path.name} · CPU ONNX"
            elif path.suffix.lower() == ".plan":
                backend, name = self._tensorrt(path), f"{path.name} · TensorRT"
            elif path.suffix.lower() in (".pt", ".pth"):
                backend, name = TorchBackend(path), f"{path.name} · PyTorch"
            else:
                raise ValueError(f"请选择 .onnx、.plan、.pt 或 .pth 模型：{path}")
        self.source, self.backend, self.name = source, backend, name

    @staticmethod
    def _onnx(path, threads):
        from pichess_onnx import OnnxBackend

        return OnnxBackend(path, threads)

    @staticmethod
    def _tensorrt(path):
        if not torch.cuda.is_available():
            raise RuntimeError("TensorRT 引擎需要支持 CUDA 的 NVIDIA GPU")
        from pichess_trt import TensorRTBackend

        return TensorRTBackend(path)

    def _generation_backend(self, path, preferred, threads):
        choices = {
            "onnx": ("CPU ONNX", lambda: self._onnx(path / "model.onnx", threads)),
            "trt": ("TensorRT", lambda: self._tensorrt(path / "model.plan")),
            "torch": ("PyTorch", lambda: TorchBackend(path / "model.pt")),
        }
        if preferred != "auto":
            name, load = choices[preferred]
            return load(), name
        for key, suffix in (("onnx", ".onnx"), ("trt", ".plan")):
            if (path / ("model" + suffix)).is_file() and (key != "trt" or torch.cuda.is_available()):
                name, load = choices[key]
                try:
                    return load(), name
                except (ImportError, OSError, RuntimeError, ValueError) as error:
                    print(f"{name} 加载失败：{error}", file=sys.stderr)
        return TorchBackend(path / "model.pt"), "PyTorch"
