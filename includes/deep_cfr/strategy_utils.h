#ifndef DEEP_CFR_STRATEGY_UTILS_H
#define DEEP_CFR_STRATEGY_UTILS_H

#include "globals.h"
#include <array>
#include <random>

std::array<float, num_action> uniform_legal_strategy(
    const legal_action_list &legal);

std::array<float, num_action> regret_match_from_advantages(
    const legal_action_list &legal,
    const std::array<float, num_action> &advantages);

action sample_legal_action(
    const legal_action_list &legal,
    const std::array<float, num_action> &strategy,
    std::mt19937 &rng);

#endif
