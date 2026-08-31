#ifndef INFO_H
#define INFO_H
#include "globals.h"
#include <cstdint>
#include <cstddef>

struct info
{
    uint64_t cards_key = 0;
    uint64_t action_key = 0;
    uint64_t meta_key = 0;
    /*
    infokey mapping condition
    ------needs more work later on to reduce space complexity-----
    */
    bool operator==(const info &other) const
    {
        return cards_key == other.cards_key &&
               action_key == other.action_key &&
               meta_key == other.meta_key;
    }
};

struct info_hash
{
    static uint64_t splitmix64(uint64_t x)
    {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    size_t operator()(const info &x) const
    {
        uint64_t h1 = splitmix64(x.cards_key);
        uint64_t h2 = splitmix64(x.action_key);
        uint64_t h3 = splitmix64(x.meta_key);

        uint64_t combined = h1 ^ (h2 << 1) ^ (h3 << 2);

        return static_cast<size_t>(combined);
    }
};

uint64_t get_cards_key(const std::array<uint8_t, 2> &hand, const std::array<uint8_t, 5> &board);
uint64_t get_actions_key(const std::array<action, max_history> &action_history, uint8_t action_count);
uint64_t get_meta_key(uint8_t board_count, uint8_t player, chip_t pot, chip_t stack, chip_t to_call);
uint64_t chip_bucket(chip_t x);

#endif