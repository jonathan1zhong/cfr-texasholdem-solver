#include "deep_cfr/training_data.h"
#include <cerrno>
#include <fstream>
#include <iomanip>
#include <sys/stat.h>

namespace
{
void ensure_directories(const std::string &directory)
{
    std::string current;
    for (size_t i = 0; i < directory.size(); i++)
    {
        current.push_back(directory[i]);
        if (directory[i] != '/' || current.size() == 1)
            continue;
        if (mkdir(current.c_str(), 0755) != 0 && errno != EEXIST)
            assert(false);
    }
    if (mkdir(directory.c_str(), 0755) != 0 && errno != EEXIST)
        assert(false);
}

void write_header(std::ofstream &output)
{
    output << "schema_version,iteration,player,weight";
    for (size_t i = 0; i < deep_cfr_feature_dim; i++)
        output << ",feature_" << i;
    for (uint8_t i = 0; i < num_action; i++)
        output << ",mask_" << static_cast<unsigned>(i);
    for (uint8_t i = 0; i < num_action; i++)
        output << ",target_" << static_cast<unsigned>(i);
    output << "\n";
}

template <typename Sample>
void write_sample(
    std::ofstream &output,
    const Sample &sample,
    float weight,
    const std::array<float, num_action> &targets)
{
    output << deep_cfr_encoder_schema_version << ','
           << sample.iteration << ','
           << static_cast<unsigned>(sample.player) << ','
           << weight;
    for (size_t i = 0; i < sample.features.values.size(); i++)
        output << ',' << sample.features.values[i];
    for (uint8_t i = 0; i < num_action; i++)
        output << ',' << sample.legal_mask[i];
    for (uint8_t i = 0; i < num_action; i++)
        output << ',' << targets[i];
    output << '\n';
}
} // namespace

reservoir_sample_sink::reservoir_sample_sink(
    const std::string &directory,
    size_t per_player_advantage_capacity,
    size_t average_strategy_capacity,
    uint32_t seed)
    : advantage_capacity(per_player_advantage_capacity),
      strategy_capacity(average_strategy_capacity),
      output_directory(directory),
      rng(seed)
{
    assert(advantage_capacity > 0);
    assert(strategy_capacity > 0);
}

void reservoir_sample_sink::record_advantage(const advantage_sample &sample)
{
    assert(sample.player < num_players);
    uint8_t updating_player = sample.player;
    uint64_t seen = ++advantage_seen[updating_player];
    std::vector<advantage_sample> &memory = advantage_memories[updating_player];
    if (memory.size() < advantage_capacity)
    {
        memory.push_back(sample);
        return;
    }

    std::uniform_int_distribution<uint64_t> dist(0, seen - 1);
    uint64_t index = dist(rng);
    if (index < memory.size())
        memory[static_cast<size_t>(index)] = sample;
}

void reservoir_sample_sink::record_strategy(const strategy_sample &sample)
{
    uint64_t seen = ++strategy_seen;
    if (strategy_memory.size() < strategy_capacity)
    {
        strategy_memory.push_back(sample);
        return;
    }

    std::uniform_int_distribution<uint64_t> dist(0, seen - 1);
    uint64_t index = dist(rng);
    if (index < strategy_memory.size())
        strategy_memory[static_cast<size_t>(index)] = sample;
}

void reservoir_sample_sink::flush()
{
    ensure_directories(output_directory);
    for (uint8_t player = 0; player < num_players; player++)
    {
        std::string path = output_directory + "/advantage_p" +
                           std::to_string(static_cast<unsigned>(player)) + ".csv";
        std::ofstream output(path.c_str(), std::ios::trunc);
        assert(output.good());
        output << std::setprecision(9);
        write_header(output);
        const std::vector<advantage_sample> &memory = advantage_memories[player];
        for (size_t i = 0; i < memory.size(); i++)
        {
            write_sample(
                output,
                memory[i],
                memory[i].sample_weight,
                memory[i].regret_targets);
        }
    }

    std::ofstream strategy_output(
        (output_directory + "/strategy.csv").c_str(),
        std::ios::trunc);
    assert(strategy_output.good());
    strategy_output << std::setprecision(9);
    write_header(strategy_output);
    for (size_t i = 0; i < strategy_memory.size(); i++)
    {
        write_sample(
            strategy_output,
            strategy_memory[i],
            strategy_memory[i].reach_weight,
            strategy_memory[i].strategy_targets);
    }
}

size_t reservoir_sample_sink::advantage_size(uint8_t updating_player) const
{
    assert(updating_player < num_players);
    return advantage_memories[updating_player].size();
}

size_t reservoir_sample_sink::strategy_size() const
{
    return strategy_memory.size();
}

csv_sample_sink::csv_sample_sink(const std::string &directory, bool write_strategy)
{
    ensure_directories(directory);
    for (uint8_t player = 0; player < num_players; player++)
    {
        std::string path = directory + "/advantage_p" +
                           std::to_string(static_cast<unsigned>(player)) + ".csv";
        advantage_outputs[player].reset(
            new std::ofstream(path.c_str(), std::ios::trunc));
        assert(advantage_outputs[player]->good());
        *advantage_outputs[player] << std::setprecision(9);
        write_header(*advantage_outputs[player]);
    }

    if (write_strategy)
    {
        strategy_output.reset(new std::ofstream(
            (directory + "/strategy.csv").c_str(),
            std::ios::trunc));
        assert(strategy_output->good());
        *strategy_output << std::setprecision(9);
        write_header(*strategy_output);
    }
}

void csv_sample_sink::record_advantage(const advantage_sample &sample)
{
    assert(sample.player < num_players);
    write_sample(
        *advantage_outputs[sample.player],
        sample,
        sample.sample_weight,
        sample.regret_targets);
    advantage_counts[sample.player]++;
}

void csv_sample_sink::record_strategy(const strategy_sample &sample)
{
    if (strategy_output)
    {
        write_sample(
            *strategy_output,
            sample,
            sample.reach_weight,
            sample.strategy_targets);
        strategy_count++;
    }
}

void csv_sample_sink::flush()
{
    for (uint8_t player = 0; player < num_players; player++)
        advantage_outputs[player]->flush();
    if (strategy_output)
        strategy_output->flush();
}

uint64_t csv_sample_sink::advantage_size(uint8_t updating_player) const
{
    assert(updating_player < num_players);
    return advantage_counts[updating_player];
}

uint64_t csv_sample_sink::strategy_size() const
{
    return strategy_count;
}
