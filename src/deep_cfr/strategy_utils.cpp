#include "deep_cfr/strategy_utils.h"
#include <algorithm>

std::array<float, num_action> uniform_legal_strategy(
    const legal_action_list &legal)
{
    assert(legal.count > 0);
    std::array<float, num_action> strategy{};
    float probability = 1.0f / static_cast<float>(legal.count);
    for (uint8_t i = 0; i < legal.count; i++)
    {
        uint8_t action_index = static_cast<uint8_t>(legal.acts[i]);
        strategy[action_index] = probability;
    }
    return strategy;
}

std::array<float, num_action> regret_match_from_advantages(
    const legal_action_list &legal,
    const std::array<float, num_action> &advantages)
{
    assert(legal.count > 0);
    std::array<float, num_action> strategy{};
    float positive_sum = 0.0f;

    for (uint8_t i = 0; i < legal.count; i++)
    {
        uint8_t action_index = static_cast<uint8_t>(legal.acts[i]);
        strategy[action_index] = std::max(advantages[action_index], 0.0f);
        positive_sum += strategy[action_index];
    }

    if (positive_sum <= 0.0f)
        return uniform_legal_strategy(legal);

    for (uint8_t i = 0; i < legal.count; i++)
    {
        uint8_t action_index = static_cast<uint8_t>(legal.acts[i]);
        strategy[action_index] /= positive_sum;
    }
    return strategy;
}

action sample_legal_action(
    const legal_action_list &legal,
    const std::array<float, num_action> &strategy,
    std::mt19937 &rng)
{
    assert(legal.count > 0);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float sample = dist(rng);
    float cumulative = 0.0f;

    for (uint8_t i = 0; i < legal.count; i++)
    {
        action candidate = legal.acts[i];
        cumulative += strategy[static_cast<uint8_t>(candidate)];
        if (sample < cumulative)
            return candidate;
    }

    return legal.acts[legal.count - 1];
}
