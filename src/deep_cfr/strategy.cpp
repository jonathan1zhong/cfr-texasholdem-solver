#include "deep_cfr/strategy.h"
#include "deep_cfr/state_encoder.h"
#include "deep_cfr/strategy_utils.h"
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <csignal>
#include <sstream>
#include <stdexcept>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

std::array<float, num_action> uniform_strategy_provider::get_strategy(
    const game_state &state,
    uint8_t acting_player,
    const legal_action_list &legal,
    float acting_player_reach_probability)
{
    (void)state;
    (void)acting_player;
    (void)acting_player_reach_probability;
    return uniform_legal_strategy(legal);
}

tabular_strategy_provider::tabular_strategy_provider(
    std::unordered_map<info, rl_node, info_hash> &node_map)
    : nodes(node_map)
{
}

std::array<float, num_action> tabular_strategy_provider::get_strategy(
    const game_state &state,
    uint8_t acting_player,
    const legal_action_list &legal,
    float acting_player_reach_probability)
{
    return nodes[state.get_info_key(acting_player)].get_strategy(
        legal,
        acting_player_reach_probability);
}

struct neural_strategy_provider::process_state
{
    FILE *requests = nullptr;
    FILE *responses = nullptr;
    pid_t pid = -1;
    bool available = false;
};

neural_strategy_provider::neural_strategy_provider(
    const std::string &python_executable,
    const std::string &server_script,
    const std::string &player0_checkpoint,
    const std::string &player1_checkpoint,
    bool strict)
    : process(new process_state()), strict(strict)
{
    if (strict && (player0_checkpoint.empty() || player1_checkpoint.empty()))
        throw std::invalid_argument("evaluation requires both player checkpoints");
    int request_pipe[2];
    int response_pipe[2];
    if (pipe(request_pipe) != 0)
        return;
    if (pipe(response_pipe) != 0)
    {
        close(request_pipe[0]);
        close(request_pipe[1]);
        return;
    }

    std::vector<std::string> arguments;
    arguments.push_back(python_executable);
    arguments.push_back(server_script);
    if (!player0_checkpoint.empty())
    {
        arguments.push_back("--checkpoint-p0");
        arguments.push_back(player0_checkpoint);
    }
    if (!player1_checkpoint.empty())
    {
        arguments.push_back("--checkpoint-p1");
        arguments.push_back(player1_checkpoint);
    }

    process->pid = fork();
    if (process->pid == 0)
    {
        dup2(request_pipe[0], STDIN_FILENO);
        dup2(response_pipe[1], STDOUT_FILENO);
        close(request_pipe[0]);
        close(request_pipe[1]);
        close(response_pipe[0]);
        close(response_pipe[1]);

        std::vector<char *> argv;
        for (size_t i = 0; i < arguments.size(); i++)
            argv.push_back(const_cast<char *>(arguments[i].c_str()));
        argv.push_back(nullptr);
        execvp(argv[0], argv.data());
        _exit(127);
    }

    close(request_pipe[0]);
    close(response_pipe[1]);
    if (process->pid < 0)
    {
        close(request_pipe[1]);
        close(response_pipe[0]);
        return;
    }

    std::signal(SIGPIPE, SIG_IGN);
    process->requests = fdopen(request_pipe[1], "w");
    process->responses = fdopen(response_pipe[0], "r");
    process->available = process->requests != nullptr &&
                         process->responses != nullptr;
}

neural_strategy_provider::~neural_strategy_provider()
{
    if (!process)
        return;

    if (process->requests != nullptr)
    {
        std::fprintf(process->requests, "QUIT\n");
        std::fflush(process->requests);
        std::fclose(process->requests);
    }
    if (process->responses != nullptr)
        std::fclose(process->responses);
    if (process->pid > 0)
        waitpid(process->pid, nullptr, 0);
}

bool neural_strategy_provider::ready() const
{
    return process && process->available;
}

std::array<float, num_action> neural_strategy_provider::get_strategy(
    const game_state &state,
    uint8_t acting_player,
    const legal_action_list &legal,
    float acting_player_reach_probability)
{
    (void)acting_player_reach_probability;
    const auto prediction_failed = [&](const std::string &message) {
        if (strict)
            throw std::runtime_error("neural prediction failed: " + message);
        return uniform_legal_strategy(legal);
    };
    if (!ready())
        return prediction_failed("prediction server is unavailable");

    infoset_features features = encode_infoset(state, acting_player, legal);
    std::fprintf(
        process->requests,
        "ADV %u %zu",
        static_cast<unsigned>(acting_player),
        deep_cfr_feature_dim);
    for (size_t i = 0; i < features.values.size(); i++)
        std::fprintf(process->requests, " %.9g", features.values[i]);
    std::fprintf(process->requests, "\n");
    if (std::fflush(process->requests) != 0)
    {
        process->available = false;
        return prediction_failed("could not write to prediction server");
    }

    char response[512];
    if (std::fgets(response, sizeof(response), process->responses) == nullptr)
    {
        process->available = false;
        return prediction_failed("prediction server closed its output");
    }

    std::istringstream input(response);
    std::string status;
    std::array<float, num_action> advantages{};
    input >> status;
    if (status != "OK")
        return prediction_failed(response);

    for (uint8_t i = 0; i < num_action; i++)
    {
        if (!(input >> advantages[i]) || !std::isfinite(advantages[i]))
            return prediction_failed("invalid advantage values");
    }
    return regret_match_from_advantages(legal, advantages);
}
