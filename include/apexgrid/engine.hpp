#pragma once
#include "data.hpp"
#include <ostream>
namespace apex {
void train_report(const Config&,std::ostream&,int trees=65,std::ostream* snapshot=nullptr);
void simulation_report(const Config&,const std::string& scenario,int day,std::ostream&,double carbon_weight=-1,double grid_cap=0);
}
