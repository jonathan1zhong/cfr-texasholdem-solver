#ifndef SOLVER_H
#define SOLVER_H
#include "info.h"
#include "gameState.h"
#include "node.h"
#include "deep_cfr/game_rules.h"
#include "deep_cfr/training_data.h"
#include "deep_cfr/strategy.h"
#include <iostream>

class cfr_solver
{
private:
    std::unordered_map<info, rl_node, info_hash> node_map;
    std::unordered_map<info, rl_node, info_hash> kuhn_node_map;
    omp::HandEvaluator evaluator;
    std::mt19937 rng;

public:
    float cfr(
        const game_state &state,
        float player0_reach_probability,
        float player1_reach_probability);
    float external_cfr(
        const game_state &state,
        uint8_t updating_player,
        float updating_player_reach_probability);
    float kuhn_external_cfr(
        const game_state &state,
        uint8_t updating_player,
        float updating_player_reach_probability);
    float deep_external_cfr(
        const game_state &state,
        uint8_t updating_player,
        float player0_reach_probability,
        float player1_reach_probability,
        uint32_t iteration,
        const deep_cfr_game &game_rules,
        strategy_provider &strategy_source,
        deep_cfr_sample_sink &sample_sink);
    void train(int iterations);
    void train_external(int iterations);
    void train_kuhn_external(int iterations);
    void train_deep_external(
        uint32_t num_iterations,
        uint32_t traversals_per_updating_player,
        const deep_cfr_game &game_rules,
        strategy_provider &strategy_source,
        deep_cfr_sample_sink &sample_sink,
        uint32_t first_iteration = 1);
    uint64_t cfr_calls = 0;
    uint64_t terminal_count = 0;
    uint64_t chance_count = 0;
    uint64_t decision_count = 0;
};

#endif
