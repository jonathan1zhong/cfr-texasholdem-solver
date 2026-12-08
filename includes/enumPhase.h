#ifndef ENUMPHASE_H
#define ENUMPHASE_H

#include <cstdint>

enum class street : uint8_t
{
    preflop = 0,
    flop = 1,
    turn = 2,
    river = 3,
    showdown = 4
};

#endif