#include "deep_cfr/state_encoder.h"

infoset_features encode_infoset(
    const game_state &state,
    uint8_t observing_player,
    const legal_action_list &legal)
{
    assert(observing_player < num_players);
    (void)legal;

    infoset_features encoded;
    size_t offset = 0;

    encoded.values[offset + observing_player] = 1.0f;
    offset += num_players;

    uint8_t street_index = static_cast<uint8_t>(state.cur_street);
    if (street_index < deep_cfr_street_count)
        encoded.values[offset + street_index] = 1.0f;
    offset += deep_cfr_street_count;

    for (size_t slot = 0; slot < state.hands[observing_player].size(); slot++)
    {
        uint8_t card = state.hands[observing_player][slot];
        if (card < deck_size)
            encoded.values[offset + slot * deck_size + card] = 1.0f;
    }
    offset += 2 * deck_size;

    for (size_t slot = 0; slot < state.board.size(); slot++)
    {
        bool visible = slot < state.board_count && state.board[slot] < deck_size;
        encoded.values[offset + slot] = visible ? 1.0f : 0.0f;
    }
    offset += state.board.size();

    for (size_t slot = 0; slot < state.board.size(); slot++)
    {
        if (slot < state.board_count && state.board[slot] < deck_size)
            encoded.values[offset + slot * deck_size + state.board[slot]] = 1.0f;
    }
    offset += state.board.size() * deck_size;

    for (uint8_t i = 0; i < state.action_count; i++)
    {
        uint8_t action_index = static_cast<uint8_t>(state.action_history[i]);
        encoded.values[offset + i * num_action + action_index] = 1.0f;
    }
    offset += max_history * num_action;

    const float starting_stack_f = static_cast<float>(starting_stack);
    encoded.values[offset++] = static_cast<float>(state.pot) /
                               (starting_stack_f * num_players);
    encoded.values[offset++] = static_cast<float>(state.stack[0]) / starting_stack_f;
    encoded.values[offset++] = static_cast<float>(state.stack[1]) / starting_stack_f;
    encoded.values[offset++] = static_cast<float>(state.committed_this_street[0]) /
                               starting_stack_f;
    encoded.values[offset++] = static_cast<float>(state.committed_this_street[1]) /
                               starting_stack_f;
    encoded.values[offset++] = static_cast<float>(state.amount_to_call()) /
                               starting_stack_f;
    encoded.values[offset++] = static_cast<float>(state.raises_this_street) /
                               max_raises_per_street;
    encoded.values[offset++] = static_cast<float>(state.actions_this_street) /
                               max_history;

    assert(offset == deep_cfr_feature_dim);
    return encoded;
}

std::array<float, num_action> make_legal_action_mask(
    const legal_action_list &legal)
{
    std::array<float, num_action> mask{};
    for (uint8_t i = 0; i < legal.count; i++)
    {
        uint8_t action_index = static_cast<uint8_t>(legal.acts[i]);
        mask[action_index] = 1.0f;
    }
    return mask;
}
