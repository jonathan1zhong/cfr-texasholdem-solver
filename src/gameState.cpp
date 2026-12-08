#include "gameState.h"

game_state game_state::sample_chance_outcome(std::mt19937 &rng) const
{
    assert(is_chance_node());

    game_state next = *this;

    // --------------------
    // Deal private cards
    // --------------------
    if (next.hands[0][0] == no_card)
    {
        uint8_t a = next.sample_card(rng);
        next.mark_card_used(a);

        uint8_t b = next.sample_card(rng);
        next.mark_card_used(b);

        uint8_t c = next.sample_card(rng);
        next.mark_card_used(c);

        uint8_t d = next.sample_card(rng);
        next.mark_card_used(d);

        if (a > b)
            std::swap(a, b);
        if (c > d)
            std::swap(c, d);

        next.hands[0] = {a, b};
        next.hands[1] = {c, d};

        next.is_chance = false;
        next.cur_street = street::preflop;
        next.current_player = sb;

        return next;
    }

    // --------------------
    // Deal flop
    // --------------------
    if (next.board_count == 0)
    {
        uint8_t c1 = next.sample_card(rng);
        next.mark_card_used(c1);

        uint8_t c2 = next.sample_card(rng);
        next.mark_card_used(c2);

        uint8_t c3 = next.sample_card(rng);
        next.mark_card_used(c3);

        if (c1 > c2)
            std::swap(c1, c2);
        if (c2 > c3)
            std::swap(c2, c3);
        if (c1 > c2)
            std::swap(c1, c2);

        next.board[0] = c1;
        next.board[1] = c2;
        next.board[2] = c3;
        next.board_count = 3;

        next.cur_street = street::flop;
        next.reset_for_new_street();

        return next;
    }

    // --------------------
    // Deal turn
    // --------------------
    if (next.board_count == 3)
    {
        uint8_t c = next.sample_card(rng);
        next.mark_card_used(c);

        next.board[3] = c;
        next.board_count = 4;

        next.cur_street = street::turn;
        next.reset_for_new_street();

        return next;
    }

    // --------------------
    // Deal river
    // --------------------
    if (next.board_count == 4)
    {
        uint8_t c = next.sample_card(rng);
        next.mark_card_used(c);

        next.board[4] = c;
        next.board_count = 5;

        next.cur_street = street::river;
        next.reset_for_new_street();

        return next;
    }
    assert(false);
    return next;
}

uint8_t game_state::sample_card(std::mt19937 &rng) const
{
    return sample_card_from_deck(deck_size, rng);
}

uint8_t game_state::sample_card_from_deck(uint8_t active_deck_size, std::mt19937 &rng) const
{
    assert(active_deck_size <= deck_size);

    int remaining = 0;
    for (uint8_t c = 0; c < active_deck_size; c++)
    {
        if (!card_used(c))
            remaining++;
    }

    assert(remaining > 0);
    std::uniform_int_distribution<int> dist(0, remaining - 1);
    int target = dist(rng);
    for (uint8_t c = 0; c < active_deck_size; c++)
    {
        if (card_used(c))
            continue;

        if (target == 0)
            return c;

        target--;
    }
    assert(false);
    return no_card;
}

game_state game_state::sample_private_card_chance_outcome(
    uint8_t active_deck_size,
    uint8_t cards_per_player,
    uint8_t first_acting_player,
    std::mt19937 &rng) const
{
    assert(is_chance_node());
    assert(active_deck_size <= deck_size);
    assert(cards_per_player <= hands[0].size());
    assert(first_acting_player < num_players);
    assert(hands[0][0] == no_card);

    game_state next = *this;

    for (uint8_t player = 0; player < num_players; player++)
    {
        for (uint8_t card_index = 0; card_index < cards_per_player; card_index++)
        {
            uint8_t card = next.sample_card_from_deck(active_deck_size, rng);
            next.mark_card_used(card);
            next.hands[player][card_index] = card;
        }

        for (uint8_t card_index = cards_per_player; card_index < hands[player].size(); card_index++)
        {
            next.hands[player][card_index] = no_card;
        }
    }

    next.is_chance = false;
    next.cur_street = street::preflop;
    next.current_player = first_acting_player;

    return next;
}

game_state game_state::sample_kuhn_chance_outcome(std::mt19937 &rng) const
{
    return sample_private_card_chance_outcome(
        kuhn_deck_size,
        kuhn_private_cards_per_player,
        sb,
        rng);
}

game_state game_state::sample_leduc_chance_outcome(std::mt19937 &rng) const
{
    assert(is_chance_node());

    if (hands[0][0] == no_card)
    {
        return sample_private_card_chance_outcome(
            leduc_deck_size,
            leduc_private_cards_per_player,
            sb,
            rng);
    }

    assert(board_count == 0);
    game_state next = *this;
    uint8_t public_card = next.sample_card_from_deck(leduc_deck_size, rng);
    next.mark_card_used(public_card);
    next.board[0] = public_card;
    next.board_count = 1;
    next.cur_street = street::flop;
    next.reset_for_new_street(sb);
    return next;
}

game_state game_state::do_action(action selected_action) const
{
    game_state next = *this;

    // Record action
    assert(!is_terminal);
    assert(!is_chance_node());
    assert(next.action_count < max_history);
    next.action_history[next.action_count++] = selected_action;
    next.actions_this_street++;

    // Fold
    if (selected_action == action::fold)
    {
        next.is_terminal = true;
        next.is_chance = false;
        next.winner = 1 - current_player;
        next.debug_check_chips("fold");
        return next;
    }

    // Call / check / bet / raise chip update
    chip_t call_amount = amount_to_call();
    chip_t cost = chips_required(selected_action, call_amount);

    assert(cost <= next.stack[current_player]);

    next.stack[current_player] -= cost;
    next.committed_this_street[current_player] += cost;
    next.pot += cost;

    // Bet / raise
    if (selected_action == action::raise_half ||
        selected_action == action::raise_full)
    {
        next.raises_this_street++;

        // After a bet/raise, opponent acts next.
        next.current_player = 1 - current_player;

        // Not terminal, not chance yet.
        next.is_terminal = false;
        next.is_chance = false;

        return next;
    }

    // Call / check
    if (next.actions_this_street >= 2 &&
        next.committed_this_street[0] == next.committed_this_street[1])
    {
        // If river betting is closed, hand is over.
        if (next.board_count == 5)
        {
            next.is_terminal = true;
            next.is_chance = false;
            return next;
        }

        // Otherwise move to chance node to deal flop/turn/river.
        next.is_terminal = false;
        next.is_chance = true;
        return next;
    }

    // Betting round not closed yet, switch player.
    next.current_player = 1 - current_player;
    next.is_terminal = false;
    next.is_chance = false;

    debug_check_chips("do_action");

    return next;
}

game_state game_state::do_kuhn_action(action selected_action) const
{
    game_state next = *this;
    assert(!is_terminal);
    assert(!is_chance_node());
    assert(next.action_count < max_history);

    const uint8_t acting_player = next.current_player;
    next.action_history[next.action_count++] = selected_action;
    next.actions_this_street++;

    if (selected_action == action::fold)
    {
        next.winner = 1 - acting_player;
        next.is_terminal = true;
        return next;
    }

    if (selected_action == action::raise_half)
    {
        next.stack[acting_player]--;
        next.committed_this_street[acting_player]++;
        next.pot++;
    }
    else if (next.committed_this_street[1 - acting_player] >
             next.committed_this_street[acting_player])
    {
        next.stack[acting_player]--;
        next.committed_this_street[acting_player]++;
        next.pot++;
    }

    const bool check_check =
        next.action_count == 2 &&
        next.action_history[0] == action::call &&
        next.action_history[1] == action::call;
    const bool called_bet =
        selected_action == action::call && next.action_count >= 2 &&
        next.action_history[next.action_count - 2] == action::raise_half;

    next.is_terminal = check_check || called_bet;
    if (!next.is_terminal)
        next.current_player = 1 - acting_player;

    next.debug_check_chips("do_kuhn_action");
    return next;
}

game_state game_state::do_leduc_action(action selected_action) const
{
    game_state next = *this;
    assert(!is_terminal);
    assert(!is_chance_node());
    assert(next.action_count < max_history);

    const uint8_t acting_player = next.current_player;
    next.action_history[next.action_count++] = selected_action;
    next.actions_this_street++;

    if (selected_action == action::fold)
    {
        next.winner = 1 - acting_player;
        next.is_terminal = true;
        next.is_chance = false;
        next.debug_check_chips("leduc fold");
        return next;
    }

    const chip_t call_amount = amount_to_call();
    chip_t cost = call_amount;
    if (selected_action == action::raise_half)
    {
        const chip_t bet_size = board_count == 0
                                    ? leduc_first_round_bet
                                    : leduc_second_round_bet;
        cost += bet_size;
        next.raises_this_street++;
    }

    assert(cost <= next.stack[acting_player]);
    next.stack[acting_player] -= cost;
    next.committed_this_street[acting_player] += cost;
    next.pot += cost;

    if (selected_action == action::raise_half)
    {
        next.current_player = 1 - acting_player;
        next.is_terminal = false;
        next.is_chance = false;
        next.debug_check_chips("leduc raise");
        return next;
    }

    const bool betting_round_closed =
        next.actions_this_street >= 2 &&
        next.committed_this_street[0] == next.committed_this_street[1];
    if (betting_round_closed)
    {
        next.is_terminal = next.board_count == 1;
        next.is_chance = !next.is_terminal;
        next.debug_check_chips("leduc round closed");
        return next;
    }

    next.current_player = 1 - acting_player;
    next.is_terminal = false;
    next.is_chance = false;
    next.debug_check_chips("leduc action");
    return next;
}

int game_state::eval_hand(
    uint8_t evaluated_player,
    omp::HandEvaluator &evaluator) const
{
    omp::Hand h = omp::Hand::empty();

    h += omp::Hand(hands[evaluated_player][0]);
    h += omp::Hand(hands[evaluated_player][1]);

    for (uint8_t i = 0; i < board_count; i++)
    {
        h += omp::Hand(board[i]);
    }

    return evaluator.evaluate(h);
}

float game_state::get_utility(
    uint8_t utility_player,
    omp::HandEvaluator &evaluator) const
{
    assert(is_terminal);
    assert(utility_player == 0 || utility_player == 1);

    // someone folded
    if (winner != no_player)
    {
        chip_t final_stack = stack[utility_player];
        if (utility_player == winner)
            final_stack += pot;
        return static_cast<float>(final_stack) - static_cast<float>(starting_stack);
    }

    // showdown
    assert(board_count == 5);

    int p0_rank = eval_hand(0, evaluator);
    int p1_rank = eval_hand(1, evaluator);

    chip_t final_stack = stack[utility_player];

    if (p0_rank > p1_rank)
    {
        if (utility_player == 0)
        {
            final_stack += pot;
        }
    }
    else if (p1_rank > p0_rank)
    {
        if (utility_player == 1)
        {
            final_stack += pot;
        }
    }
    else
    {
        // split pot
        return stack[utility_player] + pot / 2.0f -
               static_cast<float>(starting_stack);
    }
    return static_cast<float>(final_stack) - static_cast<float>(starting_stack);
}

float game_state::get_kuhn_utility(uint8_t utility_player) const
{
    assert(is_terminal);
    assert(utility_player < num_players);

    uint8_t winning_player = winner;
    if (winning_player == no_player)
        winning_player = hands[0][0] > hands[1][0] ? 0 : 1;

    chip_t final_stack = stack[utility_player];
    if (utility_player == winning_player)
        final_stack += pot;

    return static_cast<float>(final_stack) - static_cast<float>(starting_stack);
}

float game_state::get_leduc_utility(uint8_t utility_player) const
{
    assert(is_terminal);
    assert(utility_player < num_players);

    uint8_t winning_player = winner;
    if (winning_player == no_player)
    {
        assert(board_count == 1);
        const uint8_t public_rank = board[0] / leduc_copies_per_rank;
        const uint8_t player0_rank = hands[0][0] / leduc_copies_per_rank;
        const uint8_t player1_rank = hands[1][0] / leduc_copies_per_rank;
        const uint8_t player0_strength = player0_rank == public_rank
                                             ? leduc_rank_count + player0_rank
                                             : player0_rank;
        const uint8_t player1_strength = player1_rank == public_rank
                                             ? leduc_rank_count + player1_rank
                                             : player1_rank;

        if (player0_strength == player1_strength)
        {
            return static_cast<float>(stack[utility_player]) + pot / 2.0f -
                   static_cast<float>(starting_stack);
        }
        winning_player = player0_strength > player1_strength ? 0 : 1;
    }

    chip_t final_stack = stack[utility_player];
    if (utility_player == winning_player)
        final_stack += pot;
    return static_cast<float>(final_stack) - static_cast<float>(starting_stack);
}

info game_state::get_info_key(uint8_t observing_player) const
{
    info key;
    key.cards_key = get_cards_key(hands[observing_player], board);
    key.action_key = get_actions_key(action_history, action_count);
    key.meta_key = get_meta_key(
        board_count,
        observing_player,
        pot,
        stack[observing_player],
        amount_to_call());

    return key;
}

legal_action_list game_state::get_legal_actions() const
{
    // legal_action_list legal;

    // if (is_terminal || is_chance_node())
    //     return legal;

    // chip_t call_amount = amount_to_call();

    // if (call_amount > 0)
    // {
    //     legal.push(action::fold);
    //     legal.push(action::call);
    //     return legal;
    // }
    // legal.push(action::call); // check
    // return legal;

    legal_action_list legal;
    if (is_terminal || is_chance_node())
    {
        return legal;
    }
    chip_t call_amount = amount_to_call();
    bool can_raise =
        stack[current_player] > call_amount &&
        raises_this_street < max_raises_per_street;
    if (call_amount > 0)
    {
        legal.push(action::fold);
        legal.push(action::call);

        if (can_raise)
        {
            chip_t half_cost = chips_required(action::raise_half, call_amount);
            chip_t full_cost = chips_required(action::raise_full, call_amount);

            if (half_cost > call_amount)
            {
                legal.push(action::raise_half);
                if (full_cost > half_cost)
                {
                    legal.push(action::raise_full);
                }
            }
        }

        return legal;
    }
    legal.push(action::call); // check
    if (can_raise)
    {
        chip_t half_cost = chips_required(action::raise_half, call_amount);
        chip_t full_cost = chips_required(action::raise_full, call_amount);

        if (half_cost > 0)
        {
            legal.push(action::raise_half);
        }

        if (full_cost > half_cost)
        {
            legal.push(action::raise_full);
        }
    }

    return legal;
}

legal_action_list game_state::get_kuhn_legal_actions() const
{
    assert(!is_terminal);
    assert(!is_chance_node());

    legal_action_list legal;
    if (action_count == 0 ||
        (action_count == 1 && action_history[0] == action::call))
    {
        legal.push(action::call);
        legal.push(action::raise_half);
        return legal;
    }

    legal.push(action::fold);
    legal.push(action::call);
    return legal;
}

legal_action_list game_state::get_leduc_legal_actions() const
{
    legal_action_list legal;
    if (is_terminal || is_chance_node())
        return legal;

    const chip_t call_amount = amount_to_call();
    const chip_t bet_size = board_count == 0
                                ? leduc_first_round_bet
                                : leduc_second_round_bet;
    const bool can_raise =
        raises_this_street < max_raises_per_street &&
        stack[current_player] >= call_amount + bet_size;

    if (call_amount > 0)
        legal.push(action::fold);
    legal.push(action::call);
    if (can_raise)
        legal.push(action::raise_half);
    return legal;
}

void game_state::create_game()
{
    is_chance = true;
    is_terminal = false;
    current_player = sb;
    charge_blinds();
}

void game_state::create_kuhn_game()
{
    *this = game_state();
    is_chance = true;
    is_terminal = false;
    current_player = sb;

    stack = {chip_t(starting_stack - kuhn_ante), chip_t(starting_stack - kuhn_ante)};
    committed_this_street = {chip_t(kuhn_ante), chip_t(kuhn_ante)};
    pot = chip_t(kuhn_ante * num_players);

    debug_check_chips("create_kuhn_game");
}

void game_state::create_leduc_game()
{
    *this = game_state();
    is_chance = true;
    is_terminal = false;
    current_player = sb;

    stack = {chip_t(starting_stack - leduc_ante), chip_t(starting_stack - leduc_ante)};
    committed_this_street = {chip_t(leduc_ante), chip_t(leduc_ante)};
    pot = chip_t(leduc_ante * num_players);

    debug_check_chips("create_leduc_game");
}

void game_state::charge_blinds()
{

    stack[sb] -= small_blind;
    stack[bb] -= big_blind;

    committed_this_street[sb] += small_blind;
    committed_this_street[bb] += big_blind;

    pot += small_blind + big_blind;

    debug_check_chips("charge_blinds");
}

void game_state::debug_check_chips(const char *where) const
{
    chip_t total = stack[0] + stack[1] + pot;
    chip_t expected = starting_stack * num_players;

    if (total != expected)
    {
        std::cout << "Chip conservation failed at: " << where << "\n";
        std::cout << "stack[0] = " << stack[0] << "\n";
        std::cout << "stack[1] = " << stack[1] << "\n";
        std::cout << "pot = " << pot << "\n";
        std::cout << "total = " << total << "\n";
        std::cout << "expected = " << expected << "\n";
        std::cout << "current_player = " << int(current_player) << "\n";
        std::cout << "board_count = " << int(board_count) << "\n";
        std::cout << "actions_this_street = " << int(actions_this_street) << "\n";
        std::cout << "committed[0] = " << committed_this_street[0] << "\n";
        std::cout << "committed[1] = " << committed_this_street[1] << "\n";
        std::abort();
    }
}

chip_t game_state::chips_required(
    action selected_action,
    chip_t call_amount) const
{
    switch (selected_action)
    {
    case action::fold:
        return 0;

    case action::call:
        return std::min<chip_t>(call_amount, stack[current_player]);

    case action::raise_half:
    {
        chip_t raise_extra = std::max<chip_t>(big_blind, pot / 2);
        chip_t total_cost = call_amount + raise_extra;
        return chip_t(std::min<chip_t>(total_cost, stack[current_player]));
    }

    case action::raise_full:
    {
        chip_t raise_extra = std::max<chip_t>(big_blind, pot);
        chip_t total_cost = call_amount + raise_extra;
        return chip_t(std::min<chip_t>(total_cost, stack[current_player]));
    }
    }
    return 0;
}

chip_t game_state::amount_to_call() const
{
    chip_t other_commitment = committed_this_street[1 - current_player];
    chip_t own_commitment = committed_this_street[current_player];
    return other_commitment > own_commitment
               ? other_commitment - own_commitment
               : 0;
}

void game_state::reset_for_new_street(uint8_t first_acting_player)
{
    assert(first_acting_player < num_players);
    committed_this_street = {0, 0};
    raises_this_street = 0;
    actions_this_street = 0;
    is_chance = false;
    current_player = first_acting_player;
}
