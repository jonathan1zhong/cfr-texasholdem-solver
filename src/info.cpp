#include "info.h"

uint64_t get_meta_key(uint8_t board_count, uint8_t player, chip_t pot, chip_t stack, chip_t to_call)
{
    uint64_t key = 0;
    uint64_t board_code = static_cast<uint64_t>(board_count);
    uint64_t blind_code = static_cast<uint64_t>(player);
    key |= board_code << 0;
    key |= blind_code << 3;
    key |= chip_bucket(pot) << 4;
    key |= chip_bucket(stack) << 11;
    key |= chip_bucket(to_call) << 18;

    return key;
}

uint64_t get_cards_key(const std::array<uint8_t, 2> &hand, const std::array<uint8_t, 5> &board)
{
    uint64_t key = 0;
    key |= static_cast<uint64_t>(hand[0]) << 0;
    key |= static_cast<uint64_t>(hand[1]) << 6;
    key |= static_cast<uint64_t>(board[0]) << 12;
    key |= static_cast<uint64_t>(board[1]) << 18;
    key |= static_cast<uint64_t>(board[2]) << 24;
    key |= static_cast<uint64_t>(board[3]) << 30;
    key |= static_cast<uint64_t>(board[4]) << 36;
    return key;
}

uint64_t get_actions_key(const std::array<action, max_history> &action_history, uint8_t action_count)
{
    uint64_t key = 0;
    for (uint8_t i = 0; i < action_count; i++)
    {
        uint64_t a = static_cast<uint64_t>(action_history[i]);
        key |= a << (2 * i);
    }
    return key;
}

uint64_t chip_bucket(chip_t x)
{
    if (x <= 0)
        return 0;
    if (x <= 10)
        return x;
    if (x <= 50)
        return 10 + (x - 10) / 5;
    if (x <= 200)
        return 18 + (x - 50) / 10;
    return 63;
}