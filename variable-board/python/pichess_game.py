"""The rules and policy layout shared by the GUI and the native engine."""

import ctypes as C
from enum import IntEnum
from pathlib import Path
import sys


MIN_BOARD_SIZE = 4
MAX_BOARD_SIZE = 25
DEFAULT_BOARD_SIZE = 9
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

    def at(self, square, board_size):
        squares = board_size**2
        if not 0 <= square < squares:
            raise ValueError(f"Invalid square: {square}")
        return self * squares + square


def validate_board_size(size):
    if type(size) is not int or not MIN_BOARD_SIZE <= size <= MAX_BOARD_SIZE:
        raise ValueError(f"棋盘边长须为 {MIN_BOARD_SIZE}–{MAX_BOARD_SIZE} 的整数")
    return size


class Result(IntEnum):
    IN_PROGRESS = 0
    DRAW = 1
    BLACK_WIN = 2
    WHITE_WIN = 3

    @property
    def winner(self):
        return Player(self - Result.BLACK_WIN) if self >= Result.BLACK_WIN else None


def decode_action(action, board_size):
    kind, square = divmod(action, board_size**2)
    return Action(kind), square


def coordinate(square, board_size):
    row, col = divmod(square, board_size)
    return f"{chr(ord('A') + col)}{row + 1}"


class Board(C.Structure):
    _fields_ = [
        ("stock", (C.c_uint16 * 2) * 2),
        ("open_or_whole", C.c_uint16),
        ("winning_start", C.c_uint16),
        ("winning_end", C.c_uint16),
        ("cells", C.c_uint8 * (MAX_BOARD_SIZE**2)),
        ("size", C.c_uint8),
        ("current_player", C.c_uint8),
        ("result", C.c_uint8),
    ]

    @classmethod
    def initial(cls, size=DEFAULT_BOARD_SIZE):
        validate_board_size(size)
        board = cls()
        if not _core().init_board(C.byref(board), size):
            raise ValueError(f"无法初始化 {size}×{size} 棋盘")
        return board

    @property
    def squares(self):
        return self.size**2

    @property
    def action_count(self):
        return len(Action) * self.squares

    @property
    def turn(self):
        return Player(self.current_player)

    @property
    def outcome(self):
        return Result(self.result)

    def piece_at(self, square):
        if not 0 <= square < self.squares:
            raise ValueError(f"Invalid square: {square}")
        cell = self.cells[square]
        if cell:
            owner, piece = divmod(cell - 1, len(Piece))
            return Player(owner), Piece(piece)
        return None

    def legal_mask(self):
        mask = (C.c_uint8 * self.action_count)()
        _core().get_legal_moves(C.byref(self), mask)
        return mask

    def play(self, action):
        if not 0 <= action < self.action_count:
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
            "win32": "pichess_variable_core.dll",
            "darwin": "pichess_variable_core.dylib",
        }.get(sys.platform, "pichess_variable_core.so")
        path = Path(__file__).with_name(filename)
        try:
            library = C.CDLL(str(path))
        except OSError as error:
            raise RuntimeError(f"无法加载规则引擎 {path.name}。Windows 下请先运行 c\\build.ps1。") from error
        for name, output, inputs in (
            ("init_board", C.c_bool, (C.POINTER(Board), C.c_int)),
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
    if size and any(boards[index].size != boards[0].size for index in range(size)):
        raise ValueError("同一批棋盘必须有相同的边长")
    batch = boards if isinstance(boards, C.Array) else (Board * size)(*boards)
    data = (C.c_float * (size * NUM_INPUT_CHANNELS * (boards[0].squares if size else 0)))()
    _core().boards_to_tensors(batch, size, data)
    return data
