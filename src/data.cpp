#include "apexgrid/data.hpp"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <random>
#include <stdexcept>
namespace apex {
static double clamp(double x,double lo,double hi){return std::max(lo,std::min(hi,x));}
int Config::train_end() const {return warmup+(days-warmup)*65/100;}
int Config::calibration_end() const {return warmup+(days-warmup)*80/100;}
void Config::validate() const {
    if(buildings<3||buildings>40||days<100||days>730||warmup!=7)throw std::invalid_argument("buildings 3–40, days 100–730, warmup 7");
}
Dataset generate(const Config& c) {
    c.validate(); Dataset d;d.config=c;
    d.features={"temperature","temperature_squared","planned_occupancy","hour_sin","hour_cos","weekday","season_sin","season_cos","area_scaled","base_kw","cooling_factor","lag_24","lag_168","mean_previous_24","tariff","grid_carbon"};
    std::mt19937 rng(c.seed); std::uniform_real_distribution<double> u(0,1);std::normal_distribution<double> z(0,1);
    const int H=c.days*24;const double pi=std::numbers::pi;
    for(int b=0;b<c.buildings;++b){
        Building profile{b,"BLD-"+std::to_string(100+b),3200+u(rng)*22000,55+u(rng)*145,1.8+u(rng)*3.2,.7+u(rng)*.6};
        if(b%3==0){profile.base_kw*=.78;profile.cooling_factor*=.85;}
        if(b%3==2){profile.base_kw*=1.15;profile.cooling_factor*=1.23;}
        d.buildings.push_back(profile);
        std::vector<double> series;series.reserve(H);int remaining=0;double severity=0;double weather_noise=0;
        for(int t=0;t<H;++t){
            const int day=t/24,hour=t%24;const bool weekday=day%7<5;
            weather_noise=.82*weather_noise+z(rng)*.65;
            double seasonal_temp=16+12*std::sin(2*pi*(day-83)/365.);
            double temp=seasonal_temp+4.5*std::sin(2*pi*(hour-8)/24.)+weather_noise;
            double workpeak=std::exp(-std::pow((hour-12.)/5.0,2));
            double occ=clamp((weekday?.08+.86*workpeak:.06+.30*workpeak)*profile.occupancy_scale+.035*z(rng),0,1.05);
            double area=profile.square_meters/10000;
            double cooling=profile.cooling_factor*std::pow(std::max(0.,temp-20.),1.21);
            double heating=(profile.cooling_factor*.72)*std::pow(std::max(0.,10-temp),1.08);
            double load=profile.base_kw*(.78+.63*occ)+22*area*occ+cooling+heating;
            load+=4*std::sin(2*pi*day/7.)+z(rng)*(2.4+area);
            load=std::max(10.,load);
            double normal=load;
            // Faults occur only after fit period; labels are simulator truth for independent evaluation.
            if(day>=c.train_end()&&remaining==0&&u(rng)<.010){remaining=2+int(u(rng)*6);severity=18+u(rng)*85;}
            bool fault=remaining>0;
            if(fault){load+=severity*(.88+.23*u(rng));--remaining;}
            double tariff=.115+(hour>=15&&hour<=20?.16:hour>=7&&hour<=14?.07:0)+(weekday?.012:0);
            double carbon=clamp(.24+.09*std::cos(2*pi*(hour-20)/24.)+.025*z(rng),.08,.55);
            if(day>=c.warmup){
                double lag24=series.at(t-24),lag168=series.at(t-168),mean=0;
                for(int k=1;k<=24;++k)mean+=series[t-k]/24.;
                Row r{b,day,hour,load,normal,temp,occ,tariff,carbon,fault,
                    {temp,temp*temp,occ,std::sin(2*pi*hour/24.),std::cos(2*pi*hour/24.),weekday?1.:0.,
                     std::sin(2*pi*day/365.),std::cos(2*pi*day/365.),area,profile.base_kw,profile.cooling_factor,
                     lag24,lag168,mean,tariff,carbon}};
                d.rows.push_back(std::move(r));
            }
            series.push_back(load);
        }
    }
    return d;
}
Split split_chronological(const Dataset& d){
    Split s; const int t=d.config.train_end(),cal=d.config.calibration_end();
    for(std::size_t i=0;i<d.rows.size();++i){const int day=d.rows[i].day;
        if(day<t)s.train.push_back(i);else if(day<cal)s.calibration.push_back(i);else s.test.push_back(i);}
    if(s.train.empty()||s.calibration.empty()||s.test.empty())throw std::logic_error("empty split");
    return s;
}
Matrix features(const Dataset& d,const std::vector<std::size_t>& i){Matrix m;m.reserve(i.size());for(auto k:i)m.push_back(d.rows.at(k).x);return m;}
Vec targets(const Dataset& d,const std::vector<std::size_t>& i){Vec y;y.reserve(i.size());for(auto k:i)y.push_back(d.rows.at(k).demand);return y;}
double seasonal(const Row&r){return .65*r.x.at(11)+.35*r.x.at(12);}
std::vector<Vec> load_profiles(const Dataset& d){
    std::vector<Vec> profiles(d.buildings.size(),Vec(5,0));std::vector<int> counts(d.buildings.size()),peak(d.buildings.size()),off(d.buildings.size());
    std::vector<double> maxv(d.buildings.size());
    for(const Row&r:d.rows)if(r.day<d.config.train_end()){
        auto&v=profiles[r.building];v[0]+=r.demand;v[1]+=r.demand*r.demand;maxv[r.building]=std::max(maxv[r.building],r.demand);counts[r.building]++;
        if(r.hour>=15&&r.hour<=20){v[2]+=r.demand;peak[r.building]++;}else if(r.hour<=5){v[3]+=r.demand;off[r.building]++;}
    }
    for(std::size_t b=0;b<profiles.size();++b){auto&v=profiles[b];double m=v[0]/counts[b];
        v[1]=std::sqrt(std::max(0.,v[1]/counts[b]-m*m))/std::max(1.,m);
        v[2]/=std::max(1,peak[b])*m;v[3]/=std::max(1,off[b])*m;v[4]=maxv[b]/std::max(1.,m);v[0]=m/(d.buildings[b].square_meters/1000.);}
    return profiles;
}
}
