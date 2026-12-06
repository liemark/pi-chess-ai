#pragma once

#include <cstdint>

#ifdef _WIN32
#define PI_API __declspec(dllexport)
#else
#define PI_API
#endif

constexpr int MIN_BOARD_SIZE = 4;
constexpr int MAX_BOARD_SIZE = 25;
constexpr int MAX_BOARD_SQUARES = MAX_BOARD_SIZE * MAX_BOARD_SIZE;
constexpr int ACTION_TYPES = 5;
constexpr int MAX_ACTION_COUNT = ACTION_TYPES * MAX_BOARD_SQUARES;
constexpr int INPUT_CHANNELS = 10;

enum Player : uint8_t { BLACK, WHITE };
enum Piece : uint8_t { WHOLE, SMALL, LARGE };
enum Action { PLACE_WHOLE, PLACE_SMALL, PLACE_LARGE, KEEP_SMALL, KEEP_LARGE };
enum Result : uint8_t { IN_PROGRESS, DRAW, BLACK_WIN, WHITE_WIN };

struct Board {
    uint16_t stock[2][2]; // [player][small, large]
    uint16_t open_or_whole;
    uint16_t winning_start;
    uint16_t winning_end;
    uint8_t cells[MAX_BOARD_SQUARES]; // First size² cells, packed in row-major order.
    uint8_t size;
    uint8_t current_player;
    uint8_t result;

    int squares() const { return size * size; }
    int action_count() const { return ACTION_TYPES * squares(); }
};

extern "C" {
PI_API bool init_board(Board* board, int size);
PI_API void get_legal_moves(const Board* board, uint8_t* mask);
PI_API bool make_move(Board* board, int action);
PI_API void boards_to_tensors(const Board* boards, int count, float* output);
}
