#pragma once
#include <vector>
#include <string>
#include <cstddef>
#include <cstdint>
namespace apex {
using Vec = std::vector<double>;
using Matrix = std::vector<Vec>;
struct Building {
    int id{};
    std::string name;
    double square_meters{}, base_kw{}, cooling_factor{}, occupancy_scale{};
};
struct Row {
    int building{}, day{}, hour{};
    double demand{}, normal_demand{}, temperature{}, occupancy{}, tariff{}, carbon{};
    bool fault{};
    Vec x;
};
struct Config {
    int buildings=12, days=365;
    std::uint32_t seed=42;
    int warmup=7;
    int train_end() const;
    int calibration_end() const;
    void validate() const;
};
struct Dataset {
    Config config;
    std::vector<Building> buildings;
    std::vector<Row> rows;
    std::vector<std::string> features;
};
Dataset generate(const Config&);
struct Split {std::vector<std::size_t> train, calibration, test;};
Split split_chronological(const Dataset&);
Matrix features(const Dataset&,const std::vector<std::size_t>&);
Vec targets(const Dataset&,const std::vector<std::size_t>&);
double seasonal(const Row&);
std::vector<Vec> load_profiles(const Dataset&);
}
