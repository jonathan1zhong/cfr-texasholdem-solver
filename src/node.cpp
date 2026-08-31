#include "node.h"

std::array<float, num_action> rl_node::get_strategy(const legal_action_list &legal, float reach_prob)
{
    std::array<float, num_action> strat{};
    float sum = 0.0f;

    for (uint8_t i = 0; i < legal.count; i++)
    {
        uint8_t index = static_cast<uint8_t>(legal.acts[i]);
        strat[index] = cumul_regret[index] > 0.0f ? cumul_regret[index] : 0.0f;
        sum += strat[index];
    }
    if (sum > 0.0f)
    {
        for (uint8_t i = 0; i < legal.count; i++)
        {
            uint8_t index = static_cast<uint8_t>(legal.acts[i]);
            strat[index] /= sum;
            cumul_strat[index] += reach_prob * strat[index];
        }
    }
    else
    {
        float uniform = 1.0f / static_cast<float>(legal.count);
        for (uint8_t i = 0; i < legal.count; i++)
        {
            uint8_t index = static_cast<uint8_t>(legal.acts[i]);
            strat[index] = uniform;
            cumul_strat[index] += reach_prob * strat[index];
        }
    }
    cur_strat = strat;
    return strat;
}

std::array<float, num_action> rl_node::get_avg_strategy(const legal_action_list &legal)
{
    std::array<float, num_action> avg{};
    float sum = 0.0f;
    for (uint8_t i = 0; i < legal.count; i++)
    {
        uint8_t index = static_cast<uint8_t>(legal.acts[i]);
        sum += cumul_strat[index];
    }
    if (sum > 0.0f)
    {
        for (uint8_t i = 0; i < legal.count; i++)
        {
            uint8_t index = static_cast<uint8_t>(legal.acts[i]);
            avg[index] = cumul_strat[index] / sum;
        }
    }
    else
    {
        float uniform = 1.0f / static_cast<float>(legal.count);
        for (uint8_t i = 0; i < legal.count; i++)
        {
            uint8_t index = static_cast<uint8_t>(legal.acts[i]);
            avg[index] = uniform;
        }
    }
    return avg;
}
int rl_node::getAction(const std::array<float, num_action> &strategy, std::mt19937 &rng)
{
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng);
    int i = 0;
    float cumul_prob = 0.0;
    while (i < num_action - 1)
    {
        cumul_prob += strategy[i];
        if (r < cumul_prob)
        {
            break;
        }
        i++;
    }
    return i;
}