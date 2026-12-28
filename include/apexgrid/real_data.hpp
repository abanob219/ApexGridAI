#pragma once
#include "data.hpp"
#include <istream>
#include <ostream>
#include <string>
namespace apex {
struct MeterRecord {long long minutes{};double usage{};};
struct MeterDataset {std::vector<MeterRecord> records;std::string first_timestamp,last_timestamp;};
MeterDataset load_steel_csv(std::istream&);
struct MeterForecastData {Matrix x;Vec y,persistence,seasonal;std::vector<long long> target_times,origin_times;std::vector<std::string> features;};
MeterForecastData meter_features(const MeterDataset&,int horizon_steps=4);
void real_benchmark(std::istream&,std::ostream&,std::uint32_t seed=42,int trees=65,int horizon_steps=4);
}
