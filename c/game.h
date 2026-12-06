#pragma once

#include <cstdint>

#ifdef _WIN32
#define PI_API __declspec(dllexport)
#else
#define PI_API
#endif

constexpr int BOARD_SIZE = 9;
constexpr int BOARD_SQUARES = BOARD_SIZE * BOARD_SIZE;
constexpr int ACTION_TYPES = 5;
constexpr int ACTION_COUNT = ACTION_TYPES * BOARD_SQUARES;
constexpr int INPUT_CHANNELS = 10;

enum Player : uint8_t { BLACK, WHITE };
enum Piece : uint8_t { WHOLE, SMALL, LARGE };
enum Action { PLACE_WHOLE, PLACE_SMALL, PLACE_LARGE, KEEP_SMALL, KEEP_LARGE };
enum Result : uint8_t { IN_PROGRESS, DRAW, BLACK_WIN, WHITE_WIN };

struct Board {
    uint8_t cells[BOARD_SQUARES]; // 0 is empty, followed by black and white piece types.
    uint8_t stock[2][2];         // [player][small, large]
    uint8_t current_player;
    uint8_t result;
    uint8_t open_or_whole;
    uint8_t winning_start;
    uint8_t winning_end;
};

extern "C" {
PI_API void init_board(Board* board);
PI_API void get_legal_moves(const Board* board, uint8_t* mask);
PI_API bool make_move(Board* board, int action);
PI_API void boards_to_tensors(const Board* boards, int count, float* output);
}
