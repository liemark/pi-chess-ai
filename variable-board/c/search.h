#pragma once

#include "game.h"

extern "C" {
PI_API void* mcts_create(int games, uint32_t seed);
PI_API void mcts_destroy(void* batch);
PI_API void mcts_seed(void* batch, int game, uint32_t seed);
PI_API void mcts_start(void* batch, int game, const Board* board, int simulations, bool noise);
PI_API int mcts_requests(void* batch, Board* boards);
PI_API int mcts_prefetch_candidates(void* batch, Board* boards, int capacity);
PI_API void mcts_feed_weighted(void* batch, const float* logits, const float* values, const float* weights, int action_count);
PI_API float mcts_root_value(void* batch, int game);
PI_API bool mcts_policy(void* batch, int game, float* policy);
PI_API int mcts_root_stats(void* batch, int game, float* q_values, int* visits);
PI_API void mcts_root_proofs(void* batch, int game, int* outcomes, int* plies);
}
