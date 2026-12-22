#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace training {
struct Source {
    std::string kind,pack;
    int owner,offset;
};
struct Layout {
    int width,dim,depth,ff,vocabulary,rows,embedding;
    float base,gain;
    uint64_t seed;
};
struct Config {
    Layout model;
    std::vector<std::vector<int>> grid;
    int port,memory,cache;
    float eta;
    int accumulation;
    int length,contexts,documents,warm,slots,lanes,ahead;
    uint64_t seed;
    std::string dictionary;
    std::vector<Source> sources;
    bool cycle;
};
Config configure(const std::string& path);
} // namespace training
