#pragma once
#include "data.hpp"
#include <string>
namespace apex {
struct FlexibleTask {std::string id;int building{}, earliest{}, deadline{}, units{}, max_per_hour{};};
struct ScheduleInput {Vec base,tariff,carbon;std::vector<int> capacity;std::vector<FlexibleTask> tasks;double carbon_weight=0;};
struct Allocation {std::string task;int hour{},units{};};
struct ScheduleResult {bool feasible{};int requested{},served{};double objective{},cost{},emissions{};Vec added,combined;std::vector<Allocation> allocations;};
ScheduleResult allocate_earliest(const ScheduleInput&);
ScheduleResult allocate_min_cost(const ScheduleInput&);
bool verify_allocation(const ScheduleInput&,const ScheduleResult&);
struct BatteryInput {Vec load,tariff,carbon;int capacity=80,initial_soc=40,max_charge=20,max_discharge=20;double efficiency=.92,carbon_weight=0,hard_grid_cap=0,peak_target=0,peak_weight=0;};
struct BatteryResult {bool feasible{};Vec grid,soc,charge,discharge;double cost{},emissions{},objective{},peak{};};
BatteryResult optimize_battery(const BatteryInput&);
BatteryResult baseline_battery(const BatteryInput&);
bool verify_battery(const BatteryInput&,const BatteryResult&);
struct Scenario {std::string name;ScheduleInput tasks;BatteryInput battery;};
Scenario make_scenario(const Dataset&,const Vec& day_forecast,int day,std::string name);
}
