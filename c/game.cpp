#include "game.h"

#include <algorithm>
#include <utility>

namespace {
constexpr uint8_t NO_SQUARE = BOARD_SQUARES;
constexpr std::pair<int, int> DIRECTIONS[] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};
constexpr int INTEGER_MASS[] = {1, -3, 4};
constexpr int PI_MASS[] = {0, 1, -1};

int square_at(int row, int col) {
    if (row < 0 || row >= BOARD_SIZE || col < 0 || col >= BOARD_SIZE) {
        return -1;
    }
    return row * BOARD_SIZE + col;
}

uint8_t cell_for(int player, int piece) {
    return static_cast<uint8_t>(1 + 3 * player + piece);
}

int owner_of(uint8_t cell) {
    return cell == 0 ? -1 : (cell - 1) / 3;
}

int piece_of(uint8_t cell) {
    return (cell - 1) % 3;
}

int matching_square(const Board& board, int row, int col, int player) {
    const int square = square_at(row, col);
    if (square >= 0 && owner_of(board.cells[square]) == player) {
        return square;
    }
    return -1;
}

bool is_legal(const Board& board, int type, int square) {
    const uint8_t cell = board.cells[square];
    if (type >= KEEP_SMALL) {
        return cell != 0 && piece_of(cell) == WHOLE;
    }
    return cell == 0 && (type == PLACE_WHOLE || board.stock[board.current_player][type - 1] > 0);
}

bool find_win(Board& board, int square, int player) {
    const int row = square / BOARD_SIZE;
    const int col = square % BOARD_SIZE;
    for (const auto& [dy, dx] : DIRECTIONS) {
        int first = 0;
        int last = 0;
        while (matching_square(board, row + (first - 1) * dy, col + (first - 1) * dx, player) >= 0) {
            --first;
        }
        while (matching_square(board, row + (last + 1) * dy, col + (last + 1) * dx, player) >= 0) {
            ++last;
        }
        // Pi requires at least four pieces since each piece weighs at most one.
        if (last - first < 3) {
            continue;
        }
        int integer_mass = 0;
        int pi_mass = 0;
        for (int offset = first; offset <= last; ++offset) {
            const int line_square = square_at(row + offset * dy, col + offset * dx);
            const int piece = piece_of(board.cells[line_square]);
            integer_mass += INTEGER_MASS[piece];
            pi_mass += PI_MASS[piece];
        }
        // Since pi is irrational, the whole run must match both coefficients.
        if (integer_mass == 0 && pi_mass == 1) {
            board.winning_start = static_cast<uint8_t>(square_at(row + first * dy, col + first * dx));
            board.winning_end = static_cast<uint8_t>(square_at(row + last * dy, col + last * dx));
            return true;
        }
    }
    return false;
}
}

void init_board(Board* board) {
    *board = {};
    board->current_player = BLACK;
    board->open_or_whole = BOARD_SQUARES;
    board->winning_start = NO_SQUARE;
    board->winning_end = NO_SQUARE;
}

void get_legal_moves(const Board* board, uint8_t* mask) {
    std::fill_n(mask, ACTION_COUNT, uint8_t{0});
    if (board->result != IN_PROGRESS) {
        return;
    }
    for (int type = 0; type < ACTION_TYPES; ++type) {
        for (int square = 0; square < BOARD_SQUARES; ++square) {
            mask[type * BOARD_SQUARES + square] = is_legal(*board, type, square);
        }
    }
}

bool make_move(Board* board, int action) {
    if (board->result != IN_PROGRESS || action < 0 || action >= ACTION_COUNT) {
        return false;
    }
    const int type = action / BOARD_SQUARES;
    const int square = action % BOARD_SQUARES;
    if (!is_legal(*board, type, square)) {
        return false;
    }

    int owner = board->current_player;
    if (type >= KEEP_SMALL) {
        owner = owner_of(board->cells[square]);
        const int retained = type == KEEP_SMALL ? SMALL : LARGE;
        board->cells[square] = cell_for(owner, retained);
        ++board->stock[owner][retained == SMALL ? 1 : 0];
    } else {
        board->cells[square] = cell_for(owner, type);
        if (type != PLACE_WHOLE) {
            --board->stock[owner][type - 1];
        }
    }
    board->current_player = 1 - board->current_player;
    if (type != PLACE_WHOLE) {
        --board->open_or_whole;
    }
    if (find_win(*board, square, owner)) {
        board->result = owner == BLACK ? BLACK_WIN : WHITE_WIN;
    } else if (board->open_or_whole == 0) {
        board->result = DRAW;
    }
    return true;
}

void boards_to_tensors(const Board* boards, int count, float* output) {
    for (int i = 0; i < count; ++i) {
        const Board& board = boards[i];
        float* planes = output + i * INPUT_CHANNELS * BOARD_SQUARES;
        std::fill_n(planes, 6 * BOARD_SQUARES, 0.0f);
        for (int square = 0; square < BOARD_SQUARES; ++square) {
            const uint8_t cell = board.cells[square];
            if (cell != 0) {
                const int side = owner_of(cell) != board.current_player;
                planes[(3 * side + piece_of(cell)) * BOARD_SQUARES + square] = 1.0f;
            }
        }
        for (int side = 0; side < 2; ++side) {
            const int player = board.current_player ^ side;
            for (int fragment = 0; fragment < 2; ++fragment) {
                const float stock = static_cast<float>(board.stock[player][fragment]) / BOARD_SQUARES;
                std::fill_n(planes + (6 + 2 * side + fragment) * BOARD_SQUARES, BOARD_SQUARES, stock);
            }
        }
    }
}
