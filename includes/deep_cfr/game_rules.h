#ifndef DEEP_CFR_GAME_RULES_H
#define DEEP_CFR_GAME_RULES_H

#include "gameState.h"

class deep_cfr_game
{
public:
    virtual ~deep_cfr_game() {}

    virtual game_state create_root() const = 0;
    virtual game_state sample_chance(
        const game_state &state,
        std::mt19937 &rng) const = 0;
    virtual legal_action_list get_legal_actions(
        const game_state &state) const = 0;
    virtual game_state do_action(
        const game_state &state,
        action selected_action) const = 0;
    virtual float get_utility(
        const game_state &state,
        uint8_t utility_player,
        omp::HandEvaluator &evaluator) const = 0;
};

class kuhn_deep_cfr_game : public deep_cfr_game
{
public:
    game_state create_root() const override;
    game_state sample_chance(
        const game_state &state,
        std::mt19937 &rng) const override;
    legal_action_list get_legal_actions(
        const game_state &state) const override;
    game_state do_action(
        const game_state &state,
        action selected_action) const override;
    float get_utility(
        const game_state &state,
        uint8_t utility_player,
        omp::HandEvaluator &evaluator) const override;
};

class leduc_deep_cfr_game : public deep_cfr_game
{
public:
    game_state create_root() const override;
    game_state sample_chance(
        const game_state &state,
        std::mt19937 &rng) const override;
    legal_action_list get_legal_actions(
        const game_state &state) const override;
    game_state do_action(
        const game_state &state,
        action selected_action) const override;
    float get_utility(
        const game_state &state,
        uint8_t utility_player,
        omp::HandEvaluator &evaluator) const override;
};

class poker_deep_cfr_game : public deep_cfr_game
{
public:
    game_state create_root() const override;
    game_state sample_chance(
        const game_state &state,
        std::mt19937 &rng) const override;
    legal_action_list get_legal_actions(
        const game_state &state) const override;
    game_state do_action(
        const game_state &state,
        action selected_action) const override;
    float get_utility(
        const game_state &state,
        uint8_t utility_player,
        omp::HandEvaluator &evaluator) const override;
};

#endif
