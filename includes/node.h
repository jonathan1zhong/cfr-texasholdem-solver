#ifndef NODE_H
#define NODE_H
#include "globals.h"

// stores cumulative regret/strategy, current strategy
struct rl_node
{
    std::array<float, num_action> cumul_strat = {};
    std::array<float, num_action> cumul_regret = {};
    std::array<float, num_action> cur_strat = {};

    std::array<float, num_action> get_strategy(const legal_action_list &legal, float reach_prob);
    std::array<float, num_action> get_avg_strategy(const legal_action_list &legal);
    int getAction(const std::array<float, num_action> &strategy, std::mt19937 &rng);
};

#endif