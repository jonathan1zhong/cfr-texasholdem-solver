#ifndef DEEP_CFR_STRATEGY_H
#define DEEP_CFR_STRATEGY_H

#include "gameState.h"
#include "node.h"
#include <array>
#include <memory>
#include <string>
#include <unordered_map>

class strategy_provider
{
public:
    virtual ~strategy_provider() {}

    virtual std::array<float, num_action> get_strategy(
        const game_state &state,
        uint8_t acting_player,
        const legal_action_list &legal,
        float acting_player_reach_probability) = 0;
};

class uniform_strategy_provider : public strategy_provider
{
public:
    std::array<float, num_action> get_strategy(
        const game_state &state,
        uint8_t acting_player,
        const legal_action_list &legal,
        float acting_player_reach_probability) override;
};

class tabular_strategy_provider : public strategy_provider
{
private:
    std::unordered_map<info, rl_node, info_hash> &nodes;

public:
    explicit tabular_strategy_provider(
        std::unordered_map<info, rl_node, info_hash> &node_map);

    std::array<float, num_action> get_strategy(
        const game_state &state,
        uint8_t acting_player,
        const legal_action_list &legal,
        float acting_player_reach_probability) override;
};

class neural_strategy_provider : public strategy_provider
{
private:
    struct process_state;
    std::unique_ptr<process_state> process;
    bool strict;

public:
    neural_strategy_provider(
        const std::string &python_executable,
        const std::string &server_script,
        const std::string &player0_checkpoint = "",
        const std::string &player1_checkpoint = "",
        bool strict = false);
    ~neural_strategy_provider();

    bool ready() const;

    std::array<float, num_action> get_strategy(
        const game_state &state,
        uint8_t acting_player,
        const legal_action_list &legal,
        float acting_player_reach_probability) override;
};

#endif
