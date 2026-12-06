"""The rules and policy layout shared by the GUI and the native engine."""

import ctypes as C
from enum import IntEnum
from pathlib import Path
import sys


BOARD_SIZE = 9
BOARD_SQUARES = BOARD_SIZE**2
NUM_INPUT_CHANNELS = 10


class Player(IntEnum):
    BLACK = 0
    WHITE = 1


class Piece(IntEnum):
    WHOLE = 0
    SMALL = 1
    LARGE = 2


class Action(IntEnum):
    PLACE_WHOLE = 0
    PLACE_SMALL = 1
    PLACE_LARGE = 2
    KEEP_SMALL = 3
    KEEP_LARGE = 4

    def at(self, square):
        if not 0 <= square < BOARD_SQUARES:
            raise ValueError(f"Invalid square: {square}")
        return self * BOARD_SQUARES + square


ACTION_COUNT = len(Action) * BOARD_SQUARES


class Result(IntEnum):
    IN_PROGRESS = 0
    DRAW = 1
    BLACK_WIN = 2
    WHITE_WIN = 3

    @property
    def winner(self):
        return Player(self - Result.BLACK_WIN) if self >= Result.BLACK_WIN else None


def decode_action(action):
    kind, square = divmod(action, BOARD_SQUARES)
    return Action(kind), square


def coordinate(square):
    row, col = divmod(square, BOARD_SIZE)
    return f"{chr(ord('A') + col)}{row + 1}"


class Board(C.Structure):
    _fields_ = [
        ("cells", C.c_uint8 * BOARD_SQUARES),
        ("stock", (C.c_uint8 * 2) * 2),
        ("current_player", C.c_uint8),
        ("result", C.c_uint8),
        ("open_or_whole", C.c_uint8),
        ("winning_start", C.c_uint8),
        ("winning_end", C.c_uint8),
    ]

    @classmethod
    def initial(cls):
        board = cls()
        _core().init_board(C.byref(board))
        return board

    @property
    def turn(self):
        return Player(self.current_player)

    @property
    def outcome(self):
        return Result(self.result)

    def piece_at(self, square):
        if not 0 <= square < BOARD_SQUARES:
            raise ValueError(f"Invalid square: {square}")
        cell = self.cells[square]
        if cell:
            owner, piece = divmod(cell - 1, len(Piece))
            return Player(owner), Piece(piece)
        return None

    def legal_mask(self):
        mask = (C.c_uint8 * ACTION_COUNT)()
        _core().get_legal_moves(C.byref(self), mask)
        return mask

    def play(self, action):
        if not 0 <= action < ACTION_COUNT:
            raise ValueError(f"Illegal move: {action}")
        next_board = Board.from_buffer_copy(self)
        if not _core().make_move(C.byref(next_board), action):
            raise ValueError(f"Illegal move: {action}")
        return next_board


_library = None


def _core():
    global _library
    if _library is None:
        filename = {
            "win32": "pichess_analysis_core.dll",
            "darwin": "pichess_analysis_core.dylib",
        }.get(sys.platform, "pichess_analysis_core.so")
        path = Path(__file__).with_name(filename)
        try:
            library = C.CDLL(str(path))
        except OSError as error:
            raise RuntimeError(f"无法加载规则引擎 {path.name}。Windows 下请先运行 c\\build.ps1。") from error
        for name, output, inputs in (
            ("init_board", None, (C.POINTER(Board),)),
            ("get_legal_moves", None, (C.POINTER(Board), C.POINTER(C.c_uint8))),
            ("make_move", C.c_bool, (C.POINTER(Board), C.c_int)),
            ("boards_to_tensors", None, (C.POINTER(Board), C.c_int, C.POINTER(C.c_float))),
        ):
            function = getattr(library, name)
            function.restype = output
            function.argtypes = inputs
        _library = library
    return _library


def boards_to_tensor_data(boards, size=None):
    """Encode own/opponent piece planes, then broadcast their small/large stock counts."""
    size = len(boards) if size is None else size
    batch = boards if isinstance(boards, C.Array) else (Board * size)(*boards)
    data = (C.c_float * (size * NUM_INPUT_CHANNELS * BOARD_SQUARES))()
    _core().boards_to_tensors(batch, size, data)
    return data
