#ifndef DEEP_CFR_STATE_ENCODER_H
#define DEEP_CFR_STATE_ENCODER_H

#include "gameState.h"
#include <array>
#include <cstddef>
#include <cstdint>

constexpr uint32_t deep_cfr_encoder_schema_version = 1;
constexpr size_t deep_cfr_street_count = 4;
constexpr size_t deep_cfr_scalar_count = 8;
constexpr size_t deep_cfr_feature_dim =
    num_players +
    deep_cfr_street_count +
    (2 * deck_size) +
    5 +
    (5 * deck_size) +
    (max_history * num_action) +
    deep_cfr_scalar_count;

struct infoset_features
{
    std::array<float, deep_cfr_feature_dim> values{};
};

infoset_features encode_infoset(
    const game_state &state,
    uint8_t observing_player,
    const legal_action_list &legal);

std::array<float, num_action> make_legal_action_mask(
    const legal_action_list &legal);

#endif
