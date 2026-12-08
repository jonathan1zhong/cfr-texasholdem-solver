#ifndef DEEP_CFR_TRAINING_DATA_H
#define DEEP_CFR_TRAINING_DATA_H

#include "deep_cfr/state_encoder.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

struct advantage_sample
{
    uint32_t iteration = 0;
    uint8_t player = 0;
    infoset_features features;
    std::array<float, num_action> legal_mask{};
    std::array<float, num_action> regret_targets{};
    float sample_weight = 1.0f;
};

struct strategy_sample
{
    uint32_t iteration = 0;
    uint8_t player = 0;
    infoset_features features;
    std::array<float, num_action> legal_mask{};
    std::array<float, num_action> strategy_targets{};
    float reach_weight = 1.0f;
};

class deep_cfr_sample_sink
{
public:
    virtual ~deep_cfr_sample_sink() {}
    virtual void record_advantage(const advantage_sample &sample) = 0;
    virtual void record_strategy(const strategy_sample &sample) = 0;
    virtual void flush() = 0;
};

class reservoir_sample_sink : public deep_cfr_sample_sink
{
private:
    std::array<std::vector<advantage_sample>, num_players> advantage_memories;
    std::vector<strategy_sample> strategy_memory;
    std::array<uint64_t, num_players> advantage_seen{};
    uint64_t strategy_seen = 0;
    size_t advantage_capacity;
    size_t strategy_capacity;
    std::string output_directory;
    std::mt19937 rng;

public:
    reservoir_sample_sink(
        const std::string &directory,
        size_t per_player_advantage_capacity,
        size_t average_strategy_capacity,
        uint32_t seed = 0);

    void record_advantage(const advantage_sample &sample) override;
    void record_strategy(const strategy_sample &sample) override;
    void flush() override;

    size_t advantage_size(uint8_t updating_player) const;
    size_t strategy_size() const;
};

class csv_sample_sink : public deep_cfr_sample_sink
{
private:
    std::array<std::unique_ptr<std::ofstream>, num_players> advantage_outputs;
    std::unique_ptr<std::ofstream> strategy_output;
    std::array<uint64_t, num_players> advantage_counts{};
    uint64_t strategy_count = 0;

public:
    explicit csv_sample_sink(const std::string &directory, bool write_strategy = true);
    void record_advantage(const advantage_sample &sample) override;
    void record_strategy(const strategy_sample &sample) override;
    void flush() override;

    uint64_t advantage_size(uint8_t updating_player) const;
    uint64_t strategy_size() const;
};

#endif
