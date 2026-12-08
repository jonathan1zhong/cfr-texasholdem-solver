#include "solver.h"
#include "deep_cfr/state_encoder.h"
#include "deep_cfr/strategy_utils.h"

float cfr_solver::cfr(
    const game_state &state,
    float player0_reach_probs,
    float player1_reach_probs)
{
    cfr_calls++;
    if (state.is_terminal)
    {
        terminal_count++;
        return state.get_utility(0, evaluator);
    }
    if (state.is_chance_node())
    {
        chance_count++;
        float value = 0.0f;
        state.traverse_chance_outcome(
            [&](const game_state &next, float chance_probability)
            {
                value += chance_probability * cfr(
                                                  next,
                                                  player0_reach_probs,
                                                  player1_reach_probs);
            });
        return value;
    }
    const uint8_t acting_player = state.current_player;
    legal_action_list legal = state.get_legal_actions();
    info key = state.get_info_key(acting_player);
    rl_node &node = node_map[key];

    const float acting_player_reach_probs = acting_player == 0
                                                ? player0_reach_probs
                                                : player1_reach_probs;

    std::array<float, num_action> strategy = node.get_strategy(
        legal,
        acting_player_reach_probs);

    std::array<float, num_action> action_utils{};
    float node_util = 0.0f;
    decision_count++;

    for (uint8_t i = 0; i < legal.count; i++)
    {
        uint8_t a_index = static_cast<uint8_t>(legal.acts[i]);
        game_state next = state.do_action(legal.acts[i]);
        if (acting_player == 0)
        {
            action_utils[a_index] = cfr(
                next,
                player0_reach_probs * strategy[a_index],
                player1_reach_probs);
        }
        else
        {
            action_utils[a_index] = cfr(
                next,
                player0_reach_probs,
                player1_reach_probs * strategy[a_index]);
        }
        node_util += strategy[a_index] * action_utils[a_index];
    }
    for (uint8_t i = 0; i < legal.count; i++)
    {
        uint8_t a_index = static_cast<uint8_t>(legal.acts[i]);
        float regret;
        if (acting_player == 0)
        {
            regret = action_utils[a_index] - node_util;
            node.cumul_regret[a_index] += player1_reach_probs * regret;
        }
        else
        {
            regret = node_util - action_utils[a_index];
            node.cumul_regret[a_index] += player0_reach_probs * regret;
        }
    }
    return node_util;
}

float cfr_solver::external_cfr(
    const game_state &state,
    uint8_t updating_player,
    float updating_player_reach_probs)
{
    cfr_calls++;
    if (state.is_terminal)
    {
        terminal_count++;
        return state.get_utility(updating_player, evaluator);
    }
    if (state.is_chance_node())
    {
        chance_count++;
        game_state next = state.sample_chance_outcome(rng);
        return external_cfr(
            next,
            updating_player,
            updating_player_reach_probs);
    }
    legal_action_list legal = state.get_legal_actions();
    rl_node &node = node_map[state.get_info_key(state.current_player)];
    float strategy_reach_probs = state.current_player == updating_player
                                     ? updating_player_reach_probs
                                     : 0.0f;
    std::array<float, num_action> strategy =
        node.get_strategy(legal, strategy_reach_probs);
    decision_count++;
    if (state.current_player != updating_player)
    {
        int sample_action = node.getAction(strategy, rng);
        game_state next = state.do_action(static_cast<action>(sample_action));
        return external_cfr(
            next,
            updating_player,
            updating_player_reach_probs);
    }

    std::array<float, num_action> action_utils{};
    float node_util = 0.0f;

    for (uint8_t i = 0; i < legal.count; i++)
    {
        uint8_t a_index = static_cast<uint8_t>(legal.acts[i]);
        game_state next = state.do_action(legal.acts[i]);
        action_utils[a_index] = external_cfr(
            next,
            updating_player,
            updating_player_reach_probs * strategy[a_index]);
        node_util += strategy[a_index] * action_utils[a_index];
    }
    for (uint8_t i = 0; i < legal.count; i++)
    {
        uint8_t a_index = static_cast<uint8_t>(legal.acts[i]);
        node.cumul_regret[a_index] += action_utils[a_index] - node_util;
    }
    return node_util;
}

float cfr_solver::kuhn_external_cfr(
    const game_state &state,
    uint8_t updating_player,
    float updating_player_reach_probs)
{
    cfr_calls++;
    if (state.is_terminal)
    {
        terminal_count++;
        return state.get_kuhn_utility(updating_player);
    }
    if (state.is_chance_node())
    {
        chance_count++;
        game_state next = state.sample_kuhn_chance_outcome(rng);
        return kuhn_external_cfr(
            next,
            updating_player,
            updating_player_reach_probs);
    }

    legal_action_list legal = state.get_kuhn_legal_actions();
    rl_node &node = kuhn_node_map[state.get_info_key(state.current_player)];
    float strategy_reach_probs = state.current_player == updating_player
                                     ? updating_player_reach_probs
                                     : 0.0f;
    std::array<float, num_action> strategy =
        node.get_strategy(legal, strategy_reach_probs);
    decision_count++;

    if (state.current_player != updating_player)
    {
        int sampled_action = node.getAction(strategy, rng);
        game_state next = state.do_kuhn_action(
            static_cast<action>(sampled_action));
        return kuhn_external_cfr(
            next,
            updating_player,
            updating_player_reach_probs);
    }

    std::array<float, num_action> action_utils{};
    float node_utility = 0.0f;
    for (uint8_t i = 0; i < legal.count; i++)
    {
        uint8_t action_index = static_cast<uint8_t>(legal.acts[i]);
        game_state next = state.do_kuhn_action(legal.acts[i]);
        action_utils[action_index] = kuhn_external_cfr(
            next,
            updating_player,
            updating_player_reach_probs * strategy[action_index]);
        node_utility += strategy[action_index] * action_utils[action_index];
    }

    for (uint8_t i = 0; i < legal.count; i++)
    {
        uint8_t action_index = static_cast<uint8_t>(legal.acts[i]);
        node.cumul_regret[action_index] +=
            action_utils[action_index] - node_utility;
    }

    return node_utility;
}

float cfr_solver::deep_external_cfr(
    const game_state &state,
    uint8_t updating_player,
    float player0_reach_probs,
    float player1_reach_probs,
    uint32_t iteration,
    const deep_cfr_game &game_rules,
    strategy_provider &strategy_source,
    deep_cfr_sample_sink &sample_sink)
{
    cfr_calls++;
    if (state.is_terminal)
    {
        terminal_count++;
        return game_rules.get_utility(state, updating_player, evaluator);
    }
    if (state.is_chance_node())
    {
        chance_count++;
        game_state next = game_rules.sample_chance(state, rng);
        return deep_external_cfr(
            next,
            updating_player,
            player0_reach_probs,
            player1_reach_probs,
            iteration,
            game_rules,
            strategy_source,
            sample_sink);
    }

    const uint8_t acting_player = state.current_player;
    legal_action_list legal = game_rules.get_legal_actions(state);
    const float acting_player_reach_probs = acting_player == 0
                                                ? player0_reach_probs
                                                : player1_reach_probs;
    std::array<float, num_action> strategy = strategy_source.get_strategy(
        state,
        acting_player,
        legal,
        acting_player_reach_probs);
    infoset_features features = encode_infoset(state, acting_player, legal);
    std::array<float, num_action> legal_mask = make_legal_action_mask(legal);

    strategy_sample observed_strategy;
    observed_strategy.iteration = iteration;
    observed_strategy.player = acting_player;
    observed_strategy.features = features;
    observed_strategy.legal_mask = legal_mask;
    observed_strategy.strategy_targets = strategy;
    observed_strategy.reach_weight = acting_player_reach_probs *
                                     static_cast<float>(iteration);
    sample_sink.record_strategy(observed_strategy);

    decision_count++;
    if (acting_player != updating_player)
    {
        action sampled_action = sample_legal_action(legal, strategy, rng);
        uint8_t action_index = static_cast<uint8_t>(sampled_action);
        float action_probability = strategy[action_index];
        game_state next = game_rules.do_action(state, sampled_action);
        if (acting_player == 0)
            player0_reach_probs *= action_probability;
        else
            player1_reach_probs *= action_probability;
        return deep_external_cfr(
            next,
            updating_player,
            player0_reach_probs,
            player1_reach_probs,
            iteration,
            game_rules,
            strategy_source,
            sample_sink);
    }

    std::array<float, num_action> action_utils{};
    float node_utility = 0.0f;
    for (uint8_t i = 0; i < legal.count; i++)
    {
        action candidate = legal.acts[i];
        uint8_t action_index = static_cast<uint8_t>(candidate);
        float action_probability = strategy[action_index];
        game_state next = game_rules.do_action(state, candidate);
        float next_player0_reach_probs = player0_reach_probs;
        float next_player1_reach_probs = player1_reach_probs;
        if (acting_player == 0)
            next_player0_reach_probs *= action_probability;
        else
            next_player1_reach_probs *= action_probability;

        action_utils[action_index] = deep_external_cfr(
            next,
            updating_player,
            next_player0_reach_probs,
            next_player1_reach_probs,
            iteration,
            game_rules,
            strategy_source,
            sample_sink);
        node_utility += action_probability * action_utils[action_index];
    }

    advantage_sample observed_advantage;
    observed_advantage.iteration = iteration;
    observed_advantage.player = updating_player;
    observed_advantage.features = features;
    observed_advantage.legal_mask = legal_mask;
    observed_advantage.sample_weight = static_cast<float>(iteration);
    for (uint8_t i = 0; i < legal.count; i++)
    {
        uint8_t action_index = static_cast<uint8_t>(legal.acts[i]);
        observed_advantage.regret_targets[action_index] =
            action_utils[action_index] - node_utility;
    }
    sample_sink.record_advantage(observed_advantage);

    return node_utility;
}

void cfr_solver::train(int iterations)
{
    float total_utility = 0.0f;

    for (int i = 0; i < iterations; i++)
    {
        game_state root;
        root.create_game();
        total_utility += cfr(root, 1, 1.0f);
    }

    float avg_utility = total_utility / static_cast<float>(iterations);

    std::cout << "Average utility for player 0: "
              << avg_utility
              << std::endl;
}

void cfr_solver::train_external(int iterations)
{
    float p0_total = 0.0f;
    float p1_total = 0.0f;

    for (int i = 0; i < iterations; i++)
    {
        game_state root0;
        root0.create_game();
        p0_total += external_cfr(root0, 0, 1.0f);

        game_state root1;
        root1.create_game();
        p1_total += external_cfr(root1, 1, 1.0f);
    }

    std::cout << "Avg update utility P0: "
              << p0_total / iterations << "\n";

    std::cout << "Avg update utility P1: "
              << p1_total / iterations << "\n";
}

void cfr_solver::train_kuhn_external(int iterations)
{
    float p0_total = 0.0f;
    float p1_total = 0.0f;

    for (int i = 0; i < iterations; i++)
    {
        game_state root0;
        root0.create_kuhn_game();
        p0_total += kuhn_external_cfr(root0, 0, 1.0f);

        game_state root1;
        root1.create_kuhn_game();
        p1_total += kuhn_external_cfr(root1, 1, 1.0f);
    }

    std::cout << "Kuhn avg update utility P0: "
              << p0_total / iterations << "\n";
    std::cout << "Kuhn avg update utility P1: "
              << p1_total / iterations << "\n";
}

void cfr_solver::train_deep_external(
    uint32_t num_iterations,
    uint32_t traversals_per_updating_player,
    const deep_cfr_game &game_rules,
    strategy_provider &strategy_source,
    deep_cfr_sample_sink &sample_sink,
    uint32_t first_iteration)
{
    assert(num_iterations > 0);
    assert(traversals_per_updating_player > 0);
    std::array<float, num_players> utility_totals{};

    for (uint32_t iteration_offset = 0;
         iteration_offset < num_iterations;
         iteration_offset++)
    {
        uint32_t iteration = first_iteration + iteration_offset;
        for (uint8_t updating_player = 0;
             updating_player < num_players;
             updating_player++)
        {
            for (uint32_t traversal_index = 0;
                 traversal_index < traversals_per_updating_player;
                 traversal_index++)
            {
                game_state root = game_rules.create_root();
                utility_totals[updating_player] += deep_external_cfr(
                    root,
                    updating_player,
                    1.0f,
                    1.0f,
                    iteration,
                    game_rules,
                    strategy_source,
                    sample_sink);
            }
        }
    }

    sample_sink.flush();
    float traversal_count = static_cast<float>(
        num_iterations * traversals_per_updating_player);
    std::cout << "Deep CFR avg traversal utility P0: "
              << utility_totals[0] / traversal_count << "\n";
    std::cout << "Deep CFR avg traversal utility P1: "
              << utility_totals[1] / traversal_count << "\n";
}
