import ctypes as C
from dataclasses import dataclass

import numpy as np

from pichess_game import Action, Board, _core, validate_board_size
from pichess_model import encode_boards


FLOAT_POINTER = C.POINTER(C.c_float)
INT_POINTER = C.POINTER(C.c_int)


@dataclass(frozen=True)
class Candidate:
    action: int
    visits: int
    win_rate: float | None
    policy: float
    proven: int | None = None
    plies: int = 0


@dataclass(frozen=True)
class Analysis:
    simulations: int
    recommendation: int
    candidates: tuple[Candidate, ...]


def search_library():
    library = _core()
    if not hasattr(library, "mcts_feed_weighted"):
        raise RuntimeError("搜索 DLL 需要更新，请重新运行 c/build.ps1。")
    if library.mcts_create.argtypes is None:
        for name, result, arguments in (
            ("mcts_create", C.c_void_p, (C.c_int, C.c_uint32)),
            ("mcts_destroy", None, (C.c_void_p,)),
            ("mcts_seed", None, (C.c_void_p, C.c_int, C.c_uint32)),
            ("mcts_start", None, (C.c_void_p, C.c_int, C.POINTER(Board), C.c_int, C.c_bool)),
            ("mcts_requests", C.c_int, (C.c_void_p, C.POINTER(Board))),
            ("mcts_feed_weighted", None, (C.c_void_p, FLOAT_POINTER, FLOAT_POINTER, FLOAT_POINTER, C.c_int)),
            ("mcts_root_value", C.c_float, (C.c_void_p, C.c_int)),
            ("mcts_policy", C.c_bool, (C.c_void_p, C.c_int, FLOAT_POINTER)),
            ("mcts_root_stats", C.c_int, (C.c_void_p, C.c_int, FLOAT_POINTER, INT_POINTER)),
            ("mcts_root_proofs", None, (C.c_void_p, C.c_int, INT_POINTER, INT_POINTER)),
        ):
            function = getattr(library, name)
            function.restype = result
            function.argtypes = arguments
    return library


class SearchBatch:
    def __init__(self, capacity, board_size, seed=0):
        self.board_size = validate_board_size(board_size)
        self.action_count = len(Action) * board_size**2
        self.library = search_library()
        self.handle = self.library.mcts_create(capacity, seed)
        self.requests = (Board * capacity)()
        self.buffer = np.empty(self.action_count, np.float32)
        self.buffer_pointer = self.buffer.ctypes.data_as(FLOAT_POINTER)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.library.mcts_destroy(self.handle)
        self.handle = None

    def start(self, index, board, simulations, noise=False):
        if board.size != self.board_size:
            raise ValueError("棋盘边长与搜索批次不一致")
        self.library.mcts_start(self.handle, index, C.byref(board), simulations, noise)

    def seed(self, index, seed):
        self.library.mcts_seed(self.handle, index, seed)

    def step(self, backend):
        count = self.library.mcts_requests(self.handle, self.requests)
        if count:
            policy, _, value, weight = backend(encode_boards(self.requests, count))
            if policy.shape != (count, self.action_count) or value.shape != (count, 1) or weight.shape != (count, 1):
                raise ValueError("模型输出尺寸与搜索批次不一致")
            logits, values, weights = (output.float().cpu().contiguous().numpy() for output in (policy, value, weight))
            self.library.mcts_feed_weighted(
                self.handle, logits.ctypes.data_as(FLOAT_POINTER), values.ctypes.data_as(FLOAT_POINTER),
                weights.ctypes.data_as(FLOAT_POINTER), self.action_count,
            )
        return count

    def root_value(self, index):
        return self.library.mcts_root_value(self.handle, index)

    def policy(self, index):
        if self.library.mcts_policy(self.handle, index, self.buffer_pointer):
            return self.buffer
        return None

    def analysis(self, index):
        policy = self.policy(index)
        if policy is None:
            raise ValueError("当前局面没有可搜索的动作")
        recommendation = int(policy.argmax())
        q = np.empty(self.action_count, dtype=np.float32)
        visits = np.empty(self.action_count, dtype=np.intc)
        simulations = self.library.mcts_root_stats(self.handle, index, q.ctypes.data_as(FLOAT_POINTER),
                                                   visits.ctypes.data_as(INT_POINTER))
        outcomes = np.empty(self.action_count, dtype=np.intc)
        plies = np.empty(self.action_count, dtype=np.intc)
        self.library.mcts_root_proofs(self.handle, index, outcomes.ctypes.data_as(INT_POINTER),
                                      plies.ctypes.data_as(INT_POINTER))
        candidates = [
            Candidate(int(action), int(visits[action]), (float(q[action]) + 1) / 2, float(policy[action]),
                      int(outcomes[action]) if outcomes[action] in (-1, 0, 1) else None, int(plies[action]))
            for action in np.flatnonzero(visits)
        ]
        if not visits[recommendation]:
            candidates.append(Candidate(recommendation, 0, None, float(policy[recommendation])))
        candidates.sort(key=lambda move: (move.action != recommendation, -move.policy, move.action))
        return Analysis(simulations, recommendation, tuple(candidates))


def search_position(board, backend, simulations, cancel=None):
    with SearchBatch(1, board.size) as search:
        search.start(0, board, simulations)
        while cancel is None or not cancel.is_set():
            if not search.step(backend):
                return search.analysis(0)
