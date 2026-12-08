/*
1.hand
2.actions
3.stategy
4.regret
5.probabilty for arriving here
*/
#ifndef GAMESTATE_H
#define GAMESTATE_H

#include "enumPhase.h"
#include "info.h"
#include <HandEvaluator.h>
#include <iostream>
#include "globals.h"

struct game_state
{
    std::array<std::array<uint8_t, 2>, num_players> hands{{{no_card, no_card},
                                                           {no_card, no_card}}};
    std::array<uint8_t, 5> board{no_card, no_card, no_card, no_card, no_card};

    uint8_t board_count = 0;
    street cur_street = street::preflop;

    uint8_t action_count = 0;
    uint8_t actions_this_street = 0;
    std::array<action, max_history> action_history{};
    uint8_t current_player = sb;
    uint8_t raises_this_street = 0;
    uint8_t winner = no_player;

    std::array<chip_t, num_players> stack{starting_stack, starting_stack};
    std::array<chip_t, num_players> committed_this_street{0, 0};
    chip_t pot = 0;

    bool is_terminal = false;
    bool is_chance = false;

    uint64_t dead_cards = 0;

    legal_action_list get_legal_actions() const;
    template <typename Func>
    void traverse_chance_outcome(Func &&fn) const;
    template <typename Func>
    void traverse_leduc_chance_outcome(Func &&fn) const;
    game_state sample_chance_outcome(std::mt19937 &rng) const;
    game_state sample_kuhn_chance_outcome(std::mt19937 &rng) const;
    game_state sample_leduc_chance_outcome(std::mt19937 &rng) const;
    uint8_t sample_card(std::mt19937 &rng) const;
    game_state do_action(action selected_action) const;
    game_state do_kuhn_action(action selected_action) const;
    game_state do_leduc_action(action selected_action) const;
    int eval_hand(uint8_t evaluated_player, omp::HandEvaluator &evaluator) const;
    float get_utility(uint8_t utility_player, omp::HandEvaluator &evaluator) const;
    float get_kuhn_utility(uint8_t utility_player) const;
    float get_leduc_utility(uint8_t utility_player) const;
    info get_info_key(uint8_t observing_player) const;
    legal_action_list get_kuhn_legal_actions() const;
    legal_action_list get_leduc_legal_actions() const;
    void create_game();
    void create_kuhn_game();
    void create_leduc_game();
    void charge_blinds();

    // debugger
    void debug_check_chips(const char *where) const;

    // helper
    bool is_chance_node() const { return is_chance && !is_terminal; };
    chip_t chips_required(action selected_action, chip_t call_amount) const;
    chip_t amount_to_call() const;
    bool card_used(uint8_t card) const { return (dead_cards & (1ULL << card)) != 0; };
    void mark_card_used(uint8_t card) { dead_cards |= (1ULL << card); };
    uint8_t sample_card_from_deck(uint8_t active_deck_size, std::mt19937 &rng) const;
    game_state sample_private_card_chance_outcome(
        uint8_t active_deck_size,
        uint8_t cards_per_player,
        uint8_t first_acting_player,
        std::mt19937 &rng) const;
    void reset_for_new_street(uint8_t first_acting_player = bb);
};

template <typename Func>
void game_state::traverse_leduc_chance_outcome(Func &&fn) const
{
    assert(is_chance_node());
    if (hands[0][0] == no_card)
    {
        const double probability = 1.0 / (leduc_deck_size * (leduc_deck_size - 1));
        for (uint8_t first = 0; first < leduc_deck_size; first++)
            for (uint8_t second = 0; second < leduc_deck_size; second++)
            {
                if (first == second)
                    continue;
                game_state next = *this;
                next.hands[0] = {first, no_card};
                next.hands[1] = {second, no_card};
                next.mark_card_used(first);
                next.mark_card_used(second);
                next.is_chance = false;
                next.current_player = sb;
                fn(next, probability);
            }
        return;
    }

    assert(board_count == 0);
    const double probability = 1.0 / (leduc_deck_size - 2);
    for (uint8_t card = 0; card < leduc_deck_size; card++)
    {
        if (card_used(card))
            continue;
        game_state next = *this;
        next.board[0] = card;
        next.board_count = 1;
        next.mark_card_used(card);
        next.cur_street = street::flop;
        next.reset_for_new_street(sb);
        fn(next, probability);
    }
}

template <typename Func>
void game_state::traverse_chance_outcome(Func &&fn) const
{
    assert(is_chance_node());

    // 1. Deal private cards first
    if (hands[0][0] == no_card)
    {
        int remaining = deck_size - __builtin_popcountll(dead_cards);

        int total =
            remaining * (remaining - 1) *
            (remaining - 2) * (remaining - 3) / 4;

        float prob = 1.0f / static_cast<float>(total);

        for (uint8_t a = 0; a < deck_size; a++)
        {
            if (card_used(a))
                continue;

            for (uint8_t b = a + 1; b < deck_size; b++)
            {
                if (card_used(b))
                    continue;

                for (uint8_t c = 0; c < deck_size; c++)
                {
                    if (c == a || c == b || card_used(c))
                        continue;

                    for (uint8_t d = c + 1; d < deck_size; d++)
                    {
                        if (d == a || d == b || card_used(d))
                            continue;

                        game_state next = *this;

                        next.hands[0] = {a, b};
                        next.hands[1] = {c, d};

                        next.mark_card_used(a);
                        next.mark_card_used(b);
                        next.mark_card_used(c);
                        next.mark_card_used(d);

                        next.is_chance = false;
                        next.cur_street = street::preflop;

                        // whoever acts first preflop in your abstraction
                        next.current_player = sb;

                        fn(next, prob);
                    }
                }
            }
        }

        return;
    }

    // 2. Deal flop
    if (board_count == 0)
    {
        int remaining = deck_size - __builtin_popcountll(dead_cards);

        int total = remaining * (remaining - 1) * (remaining - 2) / 6;

        float prob = 1.0f / static_cast<float>(total);

        for (uint8_t c1 = 0; c1 < deck_size; c1++)
        {
            if (card_used(c1))
                continue;

            for (uint8_t c2 = c1 + 1; c2 < deck_size; c2++)
            {
                if (card_used(c2))
                    continue;

                for (uint8_t c3 = c2 + 1; c3 < deck_size; c3++)
                {
                    if (card_used(c3))
                        continue;

                    game_state next = *this;

                    next.board[0] = c1;
                    next.board[1] = c2;
                    next.board[2] = c3;
                    next.board_count = 3;

                    next.mark_card_used(c1);
                    next.mark_card_used(c2);
                    next.mark_card_used(c3);

                    next.cur_street = street::flop;
                    next.reset_for_new_street();

                    fn(next, prob);
                }
            }
        }

        return;
    }

    // 3. Deal turn
    if (board_count == 3)
    {
        int remaining = deck_size - __builtin_popcountll(dead_cards);
        float prob = 1.0f / static_cast<float>(remaining);

        for (uint8_t c = 0; c < deck_size; c++)
        {
            if (card_used(c))
                continue;

            game_state next = *this;

            next.board[3] = c;
            next.board_count = 4;

            next.mark_card_used(c);
            next.cur_street = street::turn;
            next.reset_for_new_street();

            fn(next, prob);
        }

        return;
    }

    // 4. Deal river
    if (board_count == 4)
    {
        int remaining = deck_size - __builtin_popcountll(dead_cards);
        float prob = 1.0f / static_cast<float>(remaining);

        for (uint8_t c = 0; c < deck_size; c++)
        {
            if (card_used(c))
                continue;

            game_state next = *this;

            next.board[4] = c;
            next.board_count = 5;

            next.mark_card_used(c);

            next.cur_street = street::river;
            next.reset_for_new_street();

            fn(next, prob);
        }

        return;
    }
}

#endif
