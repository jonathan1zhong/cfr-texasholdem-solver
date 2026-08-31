#ifndef GLOBALS_H
#define GLOBALS_H

#include <array>
#include <vector>
#include <random>
#include <cassert>

constexpr uint8_t num_action = 4;
constexpr uint8_t num_players = 2;
constexpr uint8_t no_card = 63;
constexpr uint8_t no_player = 255;
constexpr uint8_t max_history = 16;
constexpr uint8_t big_blind = 5;
constexpr uint8_t small_blind = 2;
constexpr uint8_t bb = 1;
constexpr uint8_t sb = 0;
constexpr uint8_t starting_stack = 200;
constexpr uint8_t deck_size = 9;
constexpr uint8_t kuhn_deck_size = 3;
constexpr uint8_t kuhn_private_cards_per_player = 1;
constexpr uint8_t kuhn_ante = 1;
constexpr uint8_t leduc_rank_count = 3;
constexpr uint8_t leduc_copies_per_rank = 2;
constexpr uint8_t leduc_deck_size = leduc_rank_count * leduc_copies_per_rank;
constexpr uint8_t leduc_private_cards_per_player = 1;
constexpr uint8_t leduc_ante = 1;
constexpr uint8_t leduc_first_round_bet = 2;
constexpr uint8_t leduc_second_round_bet = 4;
constexpr uint8_t max_raises_per_street = 2;
using chip_t = uint32_t;

enum class action : uint8_t
{
    fold = 0,
    call = 1,
    raise_half = 2,
    raise_full = 3
};

struct legal_action_list
{
    std::array<action, num_action> acts{};
    uint8_t count = 0;

    void push(action a)
    {
        acts[count++] = a;
    }
};

#endif
