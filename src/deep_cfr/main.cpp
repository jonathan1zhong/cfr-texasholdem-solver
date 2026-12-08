#include "deep_cfr/game_rules.h"
#include "deep_cfr/training_data.h"
#include "solver.h"
#include "deep_cfr/strategy.h"
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>

namespace
{
uint32_t parse_positive(const char *text, const char *name)
{
    long value = std::strtol(text, nullptr, 10);
    if (value <= 0)
    {
        std::cerr << name << " must be positive\n";
        std::exit(2);
    }
    return static_cast<uint32_t>(value);
}

void print_usage(const char *program)
{
    std::cerr
        << "Usage: " << program
        << " <kuhn|leduc|poker> <output_dir> <iteration> <traversals>"
        << " [python server_script checkpoint_p0 checkpoint_p1] [--no-strategy]\n";
}
} // namespace

int main(int argc, char **argv)
{
    // Positional inputs:
    // 1: game adapter (kuhn, leduc, or poker).
    // 2: directory for generated advantage and strategy CSV files.
    // 3: outer Deep CFR iteration stored as the sample weight.
    // 4: external-sampling traversals to run for each player.
    // Optional inputs 5-8 start the persistent Python advantage predictor.
    bool no_strategy = argc > 5 && std::string(argv[argc - 1]) == "--no-strategy";
    int argument_count = argc - static_cast<int>(no_strategy);
    if (argument_count != 5 && argument_count != 9)
    {
        print_usage(argv[0]);
        return 2;
    }

    std::unique_ptr<deep_cfr_game> game;
    std::string game_name = argv[1];
    if (game_name == "kuhn")
        game.reset(new kuhn_deep_cfr_game());
    else if (game_name == "leduc")
        game.reset(new leduc_deep_cfr_game());
    else if (game_name == "poker")
        game.reset(new poker_deep_cfr_game());
    else
    {
        print_usage(argv[0]);
        return 2;
    }

    uint32_t iteration = parse_positive(argv[3], "iteration");
    uint32_t traversals = parse_positive(argv[4], "traversals");
    std::unique_ptr<strategy_provider> provider;
    if (argument_count == 9)
    {
        provider.reset(new neural_strategy_provider(
            argv[5],
            argv[6],
            argv[7],
            argv[8]));
    }
    else
    {
        provider.reset(new uniform_strategy_provider());
    }

    csv_sample_sink samples(argv[2], !no_strategy);
    cfr_solver solver;
    solver.train_deep_external(
        1,
        traversals,
        *game,
        *provider,
        samples,
        iteration);

    std::cout << "Advantage samples P0: " << samples.advantage_size(0) << "\n";
    std::cout << "Advantage samples P1: " << samples.advantage_size(1) << "\n";
    if (!no_strategy)
        std::cout << "Strategy samples: " << samples.strategy_size() << "\n";
    return 0;
}
