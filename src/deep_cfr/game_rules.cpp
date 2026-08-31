#include "deep_cfr/game_rules.h"

game_state kuhn_deep_cfr_game::create_root() const
{
    game_state root;
    root.create_kuhn_game();
    return root;
}

game_state kuhn_deep_cfr_game::sample_chance(
    const game_state &state,
    std::mt19937 &rng) const
{
    return state.sample_kuhn_chance_outcome(rng);
}

legal_action_list kuhn_deep_cfr_game::get_legal_actions(
    const game_state &state) const
{
    return state.get_kuhn_legal_actions();
}

game_state kuhn_deep_cfr_game::do_action(
    const game_state &state,
    action selected_action) const
{
    return state.do_kuhn_action(selected_action);
}

float kuhn_deep_cfr_game::get_utility(
    const game_state &state,
    uint8_t utility_player,
    omp::HandEvaluator &evaluator) const
{
    (void)evaluator;
    return state.get_kuhn_utility(utility_player);
}

game_state leduc_deep_cfr_game::create_root() const
{
    game_state root;
    root.create_leduc_game();
    return root;
}

game_state leduc_deep_cfr_game::sample_chance(
    const game_state &state,
    std::mt19937 &rng) const
{
    return state.sample_leduc_chance_outcome(rng);
}

legal_action_list leduc_deep_cfr_game::get_legal_actions(
    const game_state &state) const
{
    return state.get_leduc_legal_actions();
}

game_state leduc_deep_cfr_game::do_action(
    const game_state &state,
    action selected_action) const
{
    return state.do_leduc_action(selected_action);
}

float leduc_deep_cfr_game::get_utility(
    const game_state &state,
    uint8_t utility_player,
    omp::HandEvaluator &evaluator) const
{
    (void)evaluator;
    return state.get_leduc_utility(utility_player);
}

game_state poker_deep_cfr_game::create_root() const
{
    game_state root;
    root.create_game();
    return root;
}

game_state poker_deep_cfr_game::sample_chance(
    const game_state &state,
    std::mt19937 &rng) const
{
    return state.sample_chance_outcome(rng);
}

legal_action_list poker_deep_cfr_game::get_legal_actions(
    const game_state &state) const
{
    return state.get_legal_actions();
}

game_state poker_deep_cfr_game::do_action(
    const game_state &state,
    action selected_action) const
{
    return state.do_action(selected_action);
}

float poker_deep_cfr_game::get_utility(
    const game_state &state,
    uint8_t utility_player,
    omp::HandEvaluator &evaluator) const
{
    return state.get_utility(utility_player, evaluator);
}
