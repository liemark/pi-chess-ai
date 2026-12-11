"""Speculative leaf inference for the GUI's CUDA PyTorch search."""

from collections import OrderedDict
import ctypes as C
import sys

import torch

from pichess_game import Board, NUM_INPUT_CHANNELS
from pichess_model import encode_boards
from pichess_search import FLOAT_POINTER, SearchBatch, search_library


PREFETCH_WIDTH = 16
CACHE_BYTES = 32 * 1024**2
BOARD_POINTER = C.POINTER(Board)


class _InferenceGraph:
    @torch.inference_mode()
    def __init__(self, backend, size, width):
        self.device = backend.device
        self.inputs = torch.zeros((width, NUM_INPUT_CHANNELS, size, size), dtype=torch.float32, pin_memory=True)
        self.input_pointer = C.cast(self.inputs.data_ptr(), FLOAT_POINTER)
        self.fixed = torch.empty_like(self.inputs, device=self.device)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            self.fixed.copy_(self.inputs, non_blocking=True)
            for _ in range(2):
                policy, _, value, weight = backend.network(self.fixed)
        stream.synchronize()

        self.host = tuple(torch.empty_like(head, device="cpu", pin_memory=True) for head in (policy, value, weight))
        self.arrays = tuple(tensor.numpy() for tensor in self.host)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream, capture_error_mode="thread_local"):
            self.fixed.copy_(self.inputs, non_blocking=True)
            policy, _, value, weight = backend.network(self.fixed)
            self.outputs = policy, value, weight
            for target, source in zip(self.host, self.outputs):
                target.copy_(source, non_blocking=True)

    def infer(self, encode, boards, count):
        encode(boards, count, self.input_pointer)
        self.graph.replay()
        torch.cuda.current_stream(self.device).synchronize()
        return self.arrays


class PrefetchedSearch:
    """Evaluate proposed boards early and commit only the actual next PUCT request."""

    @classmethod
    def create(cls, backend, size):
        if backend.dtype != torch.float32:
            return None
        library = search_library()
        prefetch = getattr(library, "mcts_prefetch_candidates", None)
        if prefetch is None:
            return None
        prefetch.argtypes = C.c_void_p, BOARD_POINTER, C.c_int
        prefetch.restype = C.c_int
        return cls(backend, size, library, prefetch)

    def __init__(self, backend, size, library, prefetch):
        self.backend = backend
        self.size = size
        self.library = library
        self.prefetch = prefetch
        self.boards = (Board * PREFETCH_WIDTH)()
        self.candidates = C.cast(C.byref(self.boards, C.sizeof(Board)), BOARD_POINTER)
        self.graphs = {}
        self.can_batch = True

    def _infer(self, count):
        width = 1 if count == 1 else PREFETCH_WIDTH
        if width not in self.graphs:
            try:
                self.graphs[width] = _InferenceGraph(self.backend, self.size, width)
            except (RuntimeError, NotImplementedError) as error:
                print(f"PyTorch 预取批量 {width} 使用普通推理：{error}", file=sys.stderr)
                self.graphs[width] = None
        graph = self.graphs[width]
        if graph is not None:
            return graph.infer(self.library.boards_to_tensors, self.boards, count)
        policy, _, value, weight = self.backend(encode_boards(self.boards, count))
        return tuple(head.float().cpu().contiguous().numpy() for head in (policy, value, weight))

    def search(self, board, simulations, cancel=None):
        if board.size != self.size:
            raise ValueError("棋盘边长与 PyTorch 预取搜索不一致")
        cache = OrderedDict()
        cache_limit = CACHE_BYTES // (C.sizeof(Board) + 4 * (board.action_count + 2))
        with SearchBatch(1, self.size) as batch:
            batch.start(0, board, simulations)
            while cancel is None or not cancel.is_set():
                if not self.library.mcts_requests(batch.handle, self.boards):
                    return batch.analysis(0)

                key = bytes(self.boards[0])
                if key in cache:
                    outputs = cache[key]
                    cache.move_to_end(key)
                else:
                    extra = self.prefetch(batch.handle, self.candidates, PREFETCH_WIDTH - 1) if self.can_batch else 0
                    keys = [key]
                    seen = {key}
                    for row in range(1, 1 + extra):
                        candidate = bytes(self.boards[row])
                        if candidate in seen or candidate in cache:
                            continue
                        self.boards[len(keys)] = self.boards[row]
                        seen.add(candidate)
                        keys.append(candidate)
                    try:
                        heads = self._infer(len(keys))
                    except torch.OutOfMemoryError:
                        if len(keys) == 1:
                            raise
                        self.graphs.pop(PREFETCH_WIDTH, None)
                        self.can_batch = False
                        keys = [key]
                        heads = None
                    if heads is None:
                        heads = self._infer(1)
                    outputs = tuple(head[0] for head in heads)
                    for row, candidate in enumerate(keys):
                        cache[candidate] = tuple(head[row].copy() for head in heads)
                    while len(cache) > cache_limit:
                        cache.popitem(last=False)

                if cancel is not None and cancel.is_set():
                    break
                pointers = (C.cast(output.ctypes.data, FLOAT_POINTER) for output in outputs)
                self.library.mcts_feed_weighted(batch.handle, *pointers, board.action_count)
