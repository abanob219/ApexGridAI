#include "apexgrid/real_data.hpp"
#include "apexgrid/ml.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <map>
#include <numeric>
#include <numbers>
#include <stdexcept>
#include <string>
#include <sstream>
namespace apex {
namespace {
using namespace std::chrono;
std::vector<std::string> csv(const std::string&line){
    std::vector<std::string>out;std::string field;bool quoted=false,ended=false;
    for(std::size_t i=0;i<line.size();++i){char c=line[i];if(quoted){if(c=='"'){if(i+1<line.size()&&line[i+1]=='"'){field.push_back('"');++i;}else{quoted=false;ended=true;}}else field.push_back(c);}
        else if(c==',' ){out.push_back(field);field.clear();ended=false;}else if(c=='"'&&field.empty()&&!ended){quoted=true;}else if(c=='\r'&&i+1==line.size()){}else{if(ended)throw std::invalid_argument("malformed CSV quoted field");field.push_back(c);}}
    if(quoted)throw std::invalid_argument("unterminated CSV quote");
    out.push_back(field);return out;
}
int digits(const std::string&s,std::size_t start,std::size_t count){if(start+count>s.size())throw std::invalid_argument("invalid date");int n=0;for(std::size_t i=start;i<start+count;++i){char c=s[i];if(c<'0'||c>'9')throw std::invalid_argument("invalid timestamp digit");n=10*n+c-'0';}return n;}
long long stamp(const std::string&s){if(s.size()!=16||s[2]!='/'||s[5]!='/'||s[10]!=' '||s[13]!=':')throw std::invalid_argument("timestamp must be DD/MM/YYYY HH:MM");auto y=year(digits(s,6,4));auto m=month(unsigned(digits(s,3,2)));auto d=day(unsigned(digits(s,0,2)));auto h=digits(s,11,2),mi=digits(s,14,2);year_month_day z{y,m,d};if(!z.ok()||h>23||mi>59||mi%15!=0)throw std::invalid_argument("invalid calendar or interval");
    return duration_cast<minutes>(sys_days(z).time_since_epoch()).count()+h*60+mi;}
std::string fmt(long long a){auto tp=sys_time<minutes>(minutes(a));auto daypt=floor<days>(tp);year_month_day ymd(daypt);auto delta=tp-daypt;auto h=duration_cast<hours>(delta);int m=int((delta-h).count());std::ostringstream o;o<<std::setfill('0')<<std::setw(4)<<int(ymd.year())<<'-'<<std::setw(2)<<unsigned(ymd.month())<<'-'<<std::setw(2)<<unsigned(ymd.day())<<'T'<<std::setw(2)<<h.count()<<':'<<std::setw(2)<<m;return o.str();}
double value(const std::string&s){std::size_t i=0;double v=std::stod(s,&i);if(i!=s.size()||!std::isfinite(v)||v<0||v>1e7)throw std::invalid_argument("invalid usage");return v;}
std::string q(const std::string&s){std::string out="\"";for(char c:s){if(c=='"'||c=='\\')out+='\\';out+=c;}return out+'"';}
void num(std::ostream&o,double x){if(!std::isfinite(x))throw std::logic_error("nonfinite real report");o<<std::setprecision(10)<<x;}
void metric(std::ostream&o,const RegressionMetrics&m){o<<"{\"n\":"<<m.n<<",\"mae_kwh\":";num(o,m.mae);o<<",\"rmse_kwh\":";num(o,m.rmse);o<<",\"bias_kwh\":";num(o,m.bias);o<<'}';}
template<typename T> std::vector<T> sub(const std::vector<T>&v,std::size_t a,std::size_t b){return std::vector<T>(v.begin()+a,v.begin()+b);}
double ms(steady_clock::time_point t){return duration<double,std::milli>(steady_clock::now()-t).count();}
}
MeterDataset load_steel_csv(std::istream&in){
    std::string line;if(!std::getline(in,line))throw std::invalid_argument("empty CSV");
    if(line.starts_with("\xEF\xBB\xBF"))line.erase(0,3);
    auto header=csv(line);int date=-1,kwh=-1;
    for(std::size_t i=0;i<header.size();++i){if(header[i]=="date")date=int(i);if(header[i]=="Usage_kWh")kwh=int(i);}
    if(date<0||kwh<0||date==kwh)throw std::invalid_argument("CSV needs date and Usage_kWh");
    MeterDataset d;
    while(std::getline(in,line)){if(line.empty()||line=="\r")continue;if(line.size()>16384||d.records.size()>=200000)throw std::invalid_argument("CSV size limit");
        auto f=csv(line);if(f.size()!=header.size())throw std::invalid_argument("CSV row length mismatch");d.records.push_back({stamp(f[date]),value(f[kwh])});}
    if(d.records.size()<768)throw std::invalid_argument("need at least eight days of 15-minute observations");
    std::sort(d.records.begin(),d.records.end(),[](auto&a,auto&b){return a.minutes<b.minutes;});
    for(std::size_t i=1;i<d.records.size();++i)if(d.records[i].minutes-d.records[i-1].minutes!=15)throw std::invalid_argument("duplicate or missing 15-minute timestamp; repair upstream before evaluation");
    d.first_timestamp=fmt(d.records.front().minutes);d.last_timestamp=fmt(d.records.back().minutes);return d;
}
MeterForecastData meter_features(const MeterDataset&d,int horizon_steps){
    if(horizon_steps<1||horizon_steps>96)throw std::invalid_argument("horizon 1–96 intervals");
    MeterForecastData f;const auto&z=d.records;const double pi=std::numbers::pi;
    f.features={"hour_sin","hour_cos","weekday_sin","weekday_cos","weekend","year_sin","year_cos","origin_usage","origin_minus_4","lag96","lag672","mean4_at_origin","mean96_at_origin","std96_at_origin","change4_at_origin"};
    Vec prefix(z.size()+1),squares(z.size()+1);for(std::size_t i=0;i<z.size();++i){prefix[i+1]=prefix[i]+z[i].usage;squares[i+1]=squares[i]+z[i].usage*z[i].usage;}
    for(std::size_t t=672;t<z.size();++t){auto origin=t-std::size_t(horizon_steps);auto tp=sys_time<minutes>(minutes(z[t].minutes));auto dpt=floor<days>(tp);auto hm=duration_cast<minutes>(tp-dpt).count()/60.;auto dow=weekday(dpt).c_encoding();auto y=year_month_day(dpt).year();auto dayofyear=(dpt-sys_days(y/January/1)).count();auto avg=(prefix[origin+1]-prefix[origin+1-96])/96;auto stddev=std::sqrt(std::max(0.,(squares[origin+1]-squares[origin+1-96])/96-avg*avg));
        f.x.push_back({std::sin(2*pi*hm/24),std::cos(2*pi*hm/24),std::sin(2*pi*dow/7.),std::cos(2*pi*dow/7.),(dow==0||dow==6)?1.:0.,std::sin(2*pi*dayofyear/365.),std::cos(2*pi*dayofyear/365.),z[origin].usage,z[origin-4].usage,z[t-96].usage,z[t-672].usage,(prefix[origin+1]-prefix[origin+1-4])/4,avg,stddev,z[origin].usage-z[origin-4].usage});
        f.y.push_back(z[t].usage);f.persistence.push_back(z[origin].usage);f.seasonal.push_back(z[t-96].usage);f.target_times.push_back(z[t].minutes);f.origin_times.push_back(z[origin].minutes);
    }return f;
}
void real_benchmark(std::istream&in,std::ostream&o,std::uint32_t seed,int trees,int horizon_steps){auto begin=steady_clock::now();auto raw=load_steel_csv(in);auto f=meter_features(raw,horizon_steps);auto n=f.y.size(),train=n*65/100,selection=n*72/100,cal=n*80/100;
    // Purge the h-1 target rows preceding each new partition. The fitted model,
    // early-stopping decision, and conformal calibration must be available at
    // the first forecast origin of the following partition.
    const auto gap=std::size_t(horizon_steps-1);
    if(train<=gap||selection<=train+gap||cal<=selection+gap||cal>=n)throw std::invalid_argument("insufficient observations for purged chronological split");
    const auto train_stop=train-gap, selection_stop=selection-gap,cal_stop=cal-gap;
    auto x=sub(f.x,0,train_stop);auto y=sub(f.y,0,train_stop);auto sx=sub(f.x,train,selection_stop);auto sy=sub(f.y,train,selection_stop);
    Ridge ridge;auto st=steady_clock::now();ridge.fit(x,y,20);double ridge_ms=ms(st);BoostConfig bc;bc.trees=trees;bc.seed=seed;GradientBoost tree;st=steady_clock::now();tree.fit(x,y,bc);double boost_ms=ms(st);
    GradientBoost hybrid;auto residual=y;auto rp=ridge.predict(x);for(std::size_t i=0;i<y.size();++i)residual[i]-=rp[i];bc.trees=std::max(20,trees/2);st=steady_clock::now();hybrid.fit(x,residual,bc);double hy_ms=ms(st);
    NeuralConfig nc;nc.seed=seed;NeuralRegressor nn;st=steady_clock::now();nn.fit(x,y,sx,sy,nc);double neural_ms=ms(st);
    auto p=ridge.predict(f.x),b=tree.predict(f.x),h=hybrid.predict(f.x),neural=nn.predict(f.x);for(std::size_t i=0;i<n;++i){h[i]=std::max(0.,p[i]+h[i]);p[i]=std::max(0.,p[i]);b[i]=std::max(0.,b[i]);neural[i]=std::max(0.,neural[i]);}
    std::vector<std::string> names={"persistence","seasonal_24h","ridge","gradient_boost","ridge_residual_boost","neural_mlp"};std::vector<const Vec*>pred={&f.persistence,&f.seasonal,&p,&b,&h,&neural};Vec dur={0,0,ridge_ms,boost_ms,ridge_ms+hy_ms,neural_ms};
    std::vector<RegressionMetrics> sel,test;for(auto*r:pred){sel.push_back(regression_metrics(sub(f.y,train,selection_stop),sub(*r,train,selection_stop)));test.push_back(regression_metrics(sub(f.y,cal,n),sub(*r,cal,n)));}
    auto best=std::size_t(std::min_element(sel.begin(),sel.end(),[](auto&a,auto&b){return a.mae<b.mae;})-sel.begin());const Vec& chosen=*pred[best];Vec res;for(std::size_t i=selection;i<cal_stop;++i)res.push_back(f.y[i]-chosen[i]);auto rad=conformal_radius(res,.1);auto cov=coverage(sub(f.y,cal,n),sub(chosen,cal,n),rad);
    o<<"{\"schema_version\":1,\"source\":\"UCI Steel Industry Energy Consumption (CC BY 4.0)\",\"dataset_url\":\"https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption\",\"doi\":\"10.24432/C52G8C\",\"scope\":\"retrospective multi-horizon prediction of 15-minute usage from strictly historical usage and calendar only; no simultaneous power-factor/CO2/load-type features\",\"raw_records\":"<<raw.records.size()<<",\"first_timestamp\":"<<q(raw.first_timestamp)<<",\"last_timestamp\":"<<q(raw.last_timestamp)<<",\"training_rows\":"<<train_stop<<",\"selection_rows\":"<<selection_stop-train<<",\"conformal_rows\":"<<cal_stop-selection<<",\"purged_boundary_rows\":"<<3*gap<<",\"training_last_target\":"<<q(fmt(f.target_times[train_stop-1]))<<",\"selection_first_origin\":"<<q(fmt(f.origin_times[train]))<<",\"selection_last_target\":"<<q(fmt(f.target_times[selection_stop-1]))<<",\"conformal_first_origin\":"<<q(fmt(f.origin_times[selection]))<<",\"conformal_last_target\":"<<q(fmt(f.target_times[cal_stop-1]))<<",\"holdout_first_origin\":"<<q(fmt(f.origin_times[cal]))<<",\"holdout_rows\":"<<n-cal<<",\"first_holdout_timestamp\":"<<q(fmt(f.target_times[cal]))<<",\"forecast_horizon_minutes\":"<<horizon_steps*15<<",\"selected_model\":"<<q(names[best])<<",\"models\":[";
    for(std::size_t i=0;i<names.size();++i){if(i)o<<',';o<<"{\"name\":"<<q(names[i])<<",\"selection\":";metric(o,sel[i]);o<<",\"holdout\":";metric(o,test[i]);o<<",\"train_ms\":";num(o,dur[i]);o<<'}';}
    o<<"],\"uncertainty\":{\"nominal\":0.9,\"radius_kwh\":";num(o,rad);o<<",\"holdout_coverage\":";num(o,cov.fraction);o<<"},\"neural\":{\"parameters\":"<<nn.parameters()<<",\"best_epoch\":"<<nn.best_epoch()<<"},\"trace\":[";
    std::size_t begin_trace=n>192?std::max(cal,n-192):cal;for(std::size_t i=begin_trace;i<n;++i){if(i>begin_trace)o<<',';o<<"{\"timestamp\":"<<q(fmt(f.target_times[i]))<<",\"origin\":"<<q(fmt(f.origin_times[i]))<<",\"actual_kwh\":";num(o,f.y[i]);o<<",\"forecast_kwh\":";num(o,chosen[i]);o<<",\"persistence_kwh\":";num(o,f.persistence[i]);o<<'}';}
    o<<"],\"runtime_ms\":";num(o,ms(begin));o<<",\"limitations\":[\"Single real industrial dataset; not a commercial portfolio.\",\"Rolling fixed-horizon hindcast, not live signal or autonomous control.\",\"Chronological split by target with horizon-dependent boundary purges; all features originate no later than the issue time.\",\"Split conformal coverage is empirical under time-series dependence; no production prediction guarantee.\",\"Source data were sorted by date; exact time spacing checked.\"]}\n";
}
}
