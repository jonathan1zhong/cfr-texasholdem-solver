#include "deep_cfr/exploitability.h"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char **argv)
{
    if (argc != 5)
    {
        std::cerr << "usage: leduc_exploitability MODEL_BUFFER LAST_ITERATION PYTHON SERVER_SCRIPT (checkpoint shares on stdin)\n";
        return 1;
    }
    try
    {
        size_t consumed = 0;
        const int last_iteration = std::stoi(argv[2], &consumed);
        if (last_iteration <= 0 || consumed != std::string(argv[2]).size())
            throw std::invalid_argument("LAST_ITERATION must be a positive integer");
        const auto checkpoint = [&](int player, int iteration) {
            return std::string(argv[1]) + "/player_" + std::to_string(player) +
                   "/iteration_" + std::to_string(iteration) + ".pt";
        };
        for (int index = 0; index < last_iteration; index++)
            for (int player = 0; player < num_players; player++)
            {
                const std::string path = checkpoint(player, index + 1);
                if (!std::ifstream(path).good())
                    throw std::runtime_error("missing or unreadable checkpoint: " + path);
            }

        leduc_exploitability_evaluator evaluator;
        std::cout << "iteration,policy_value_p0,policy_value_p1,best_response_p0,best_response_p1,nash_conv,exploitability\n";
        std::cout << std::setprecision(12);
        for (int index = 0; index < last_iteration; index++)
        {
            const int iteration = index + 1;
            neural_strategy_provider strategy(
                argv[3], argv[4], checkpoint(0, iteration), checkpoint(1, iteration), true);
            double share;
            if (!(std::cin >> share) || !(share > 0 && share <= 1))
                throw std::invalid_argument("expected one checkpoint share per iteration");
            evaluator.add_strategy(strategy, share, 1 - share);
            const leduc_exploitability_result result = evaluator.evaluate();
            std::cout << iteration << ',' << result.policy_value[0] << ','
                      << result.policy_value[1] << ',' << result.best_response_value[0] << ','
                      << result.best_response_value[1] << ',' << result.nash_conv << ','
                      << result.exploitability << std::endl;
        }
    }
    catch (const std::exception &error)
    {
        std::cerr << "Leduc evaluation failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
