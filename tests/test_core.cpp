#include "apexgrid/data.hpp"
#include "apexgrid/ml.hpp"
#include "apexgrid/optimization.hpp"
#include "apexgrid/snapshot.hpp"
#include "apexgrid/real_data.hpp"
#include <sstream>
#include <iomanip>
#include <chrono>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
using namespace apex;
namespace {
int checks=0;
void check(bool ok,const std::string& msg){++checks;if(!ok)throw std::runtime_error("FAIL: "+msg);}
void near(double a,double b,double eps,const std::string&m){check(std::abs(a-b)<=eps,m);}
template<class F> void throws(F fn,const std::string&m){try{fn();}catch(const std::exception&){++checks;return;}throw std::runtime_error("expected failure: "+m);}
void dataset_test(){
    Config c;c.buildings=3;c.days=100;c.seed=7;auto d=generate(c);auto d2=generate(c);
    check(d.rows.size()==3*93*24,"row count");check(d.features.size()==16,"feature count");check(d.rows[321].demand==d2.rows[321].demand,"determinism");auto s=split_chronological(d);check(s.train.size()+s.calibration.size()+s.test.size()==d.rows.size(),"split counts");
    for(auto i:s.train){check(d.rows[i].day<c.train_end()&&!d.rows[i].fault,"train clean and chronological");}
    for(auto i:s.calibration)check(d.rows[i].day>=c.train_end()&&d.rows[i].day<c.calibration_end(),"calibration time");
    for(auto i:s.test)check(d.rows[i].day>=c.calibration_end(),"test time");
    for(std::size_t i=0;i<d.rows.size();i+=37){auto&r=d.rows[i];if(r.day>=8)near(r.x[11],d.rows[i-24].demand,1e-12,"previous day lag");if(r.day>=14)near(r.x[12],d.rows[i-168].demand,1e-12,"previous week lag");}
    check(load_profiles(d).size()==3,"profile count");throws([]{Config c;c.days=1;(void)generate(c);},"invalid config");
}
void models_test(){
    Matrix x,v;Vec y,vy;
    for(int i=0;i<160;i++){double a=i%20/10.-1,b=i/20/4.-1;x.push_back({a,b});y.push_back(4+2*a-3*b);}
    Ridge ridge;ridge.fit(x,y,1e-6);check(regression_metrics(y,ridge.predict(x)).mae<1e-6,"ridge recovers linear equation");throws([&]{ridge.fit(x,y,0);},"ridge penalty");
    Vec nonlinear;for(auto&r:x)nonlinear.push_back(2+r[0]*r[0]*4+std::sin(r[1]*2));
    BoostConfig bc;bc.trees=40;bc.min_leaf=3;bc.depth=3;bc.seed=1;GradientBoost trees;trees.fit(x,nonlinear,bc);
    Vec base(nonlinear.size(),3.);check(regression_metrics(nonlinear,trees.predict(x)).mae<regression_metrics(nonlinear,base).mae,"boost learns nonlinear signal");double sum=0;for(double a:trees.importance())sum+=a;near(sum,1,1e-7,"importance norm");
    for(int i=0;i<40;i++){double a=(i%10+.5)/5.-1,b=(i/10+.5)/2.-1;v.push_back({a,b});vy.push_back(2+a*a*4+std::sin(b*2));}
    NeuralConfig nc;nc.epochs=90;nc.hidden1=12;nc.hidden2=6;nc.learning_rate=.01;nc.batch=16;nc.patience=15;nc.seed=2;NeuralRegressor nn;nn.fit(x,nonlinear,v,vy,nc);check(neural_gradient_check()<1e-8,"neural analytic gradient");check(nn.parameters()>100&&nn.best_epoch()>0,"neural model trained");check(regression_metrics(vy,nn.predict(v)).mae<regression_metrics(vy,Vec(vy.size(),3.)).mae,"MLP holdout beats fixed guess");
    Matrix cluster;std::vector<int> ycls;for(int i=0;i<100;i++){cluster.push_back({double(i%10)/15.,double(i/10)/15.});ycls.push_back(0);}for(int i=0;i<20;i++){cluster.push_back({8+double(i%10)/15.,8+double(i/10)/15.});ycls.push_back(1);}
    IsolationForest forest;Matrix normal(cluster.begin(),cluster.begin()+100);forest.fit(normal,30,64,7);check(forest.score(Vec{9,9})>forest.score(Vec{.3,.3}),"isolation score outlier");
    Logistic log;log.fit(cluster,ycls);auto cm=classification_metrics(ycls,log.score(cluster),.5);check(cm.f1>.95&&cm.auc>.99,"logistic separation");Logistic degenerate;degenerate.fit(normal,std::vector<int>(normal.size(),0));check(degenerate.score(normal[0])<.01,"one-class fallback");
    auto km=kmeans(cluster,2,48);check(km.silhouette>.9&&km.labels[0]!=km.labels.back(),"kmeans separation");
    near(conformal_radius({1,2,3,4,5,6,7,8,9,10},.2),9,1e-12,"conformal finite sample quantile");near(coverage({0,2,4},{0,0,0},2).fraction,2./3.,1e-12,"coverage identity");
    near(quantile({1,2,3,4},.5),2.5,1e-12,"median");throws([]{classification_metrics({2},{.1},.1);},"invalid label");
}
double exhaustive_schedule(const ScheduleInput&s){
    std::vector<int>remaining=s.capacity;double best=std::numeric_limits<double>::infinity();
    double base=0;for(std::size_t i=0;i<s.base.size();++i)base+=s.base[i]*(s.tariff[i]+s.carbon_weight*s.carbon[i]);
    std::function<void(int,int,std::vector<int>&,double)> search=[&](int ti,int assigned,std::vector<int>& local,double cost){
        if(ti==int(s.tasks.size())){best=std::min(best,cost);return;}
        auto&t=s.tasks[ti];if(assigned==t.units){std::vector<int> next(s.base.size());search(ti+1,0,next,cost);return;}
        for(int h=t.earliest;h<t.deadline;++h)if(remaining[h]>0&&local[h]<t.max_per_hour){--remaining[h];++local[h];search(ti,assigned+1,local,cost+s.tariff[h]+s.carbon_weight*s.carbon[h]);++remaining[h];--local[h];}
    };std::vector<int> local(s.base.size());search(0,0,local,base);return best;
}
void flow_test(){
    for(int seed=0;seed<30;++seed){ScheduleInput s;s.base={4,5,3,7};s.tariff={.3,.12,.24,.05+seed*.003};s.carbon={.3,.2,.35,.4};s.carbon_weight=seed%2?.2:0;s.capacity={2,2,1,2};s.tasks={{"a",0,0,3,2,1},{"b",1,1,4,2,2},{"c",0,0,4,1,1}};auto r=allocate_min_cost(s);check(r.feasible&&verify_allocation(s,r),"valid feasible flow");near(r.objective,exhaustive_schedule(s),1e-7,"flow vs exhaustive oracle");auto e=allocate_earliest(s);check(r.objective<=e.objective+1e-7,"flow beats earliest for feasible oracle");auto tamper=r;tamper.cost=0;check(!verify_allocation(s,tamper),"reject tampered schedule cost");tamper=r;tamper.combined[0]=std::numeric_limits<double>::quiet_NaN();check(!verify_allocation(s,tamper),"reject nonfinite load");r.allocations.front().units+=99;check(!verify_allocation(s,r),"reject tampered units");}
    ScheduleInput s;s.base={3,3};s.tariff={.1,.2};s.carbon={.3,.3};s.capacity={1,1};s.tasks={{"x",0,0,2,4,4}};auto r=allocate_min_cost(s);check(!r.feasible&&r.served==2&&verify_allocation(s,r),"max volume and shortfall");s.capacity[0]=-1;throws([&]{allocate_min_cost(s);},"negative slot cap");
}
double exhaustive_battery(const BatteryInput&s){
    double best=std::numeric_limits<double>::infinity();std::function<void(int,int,double)> f=[&](int h,int soc,double obj){if(h==int(s.load.size())){if(soc==s.initial_soc)best=std::min(best,obj);return;}for(int b=std::max(0,soc-s.max_discharge);b<=std::min(s.capacity,soc+s.max_charge);++b){int d=b-soc;double grid=s.load[h]+(d>=0?d/s.efficiency:d*s.efficiency);if(grid<0||(s.hard_grid_cap&&grid>s.hard_grid_cap+1e-9))continue;double over=std::max(0.,grid-s.peak_target);f(h+1,b,obj+grid*(s.tariff[h]+s.carbon_weight*s.carbon[h])+s.peak_weight*over*over);}};f(0,s.initial_soc,0);return best;
}
void battery_test(){
    for(int i=0;i<25;++i){BatteryInput s;s.load={3,4,3,5};s.tariff={.07,.25,.12,.09};s.carbon={.3,.4,.2,.35};s.capacity=4;s.initial_soc=2;s.max_charge=2;s.max_discharge=2;s.efficiency=.85+.005*i;s.peak_target=3.5;s.peak_weight=i%2?.01:0;s.carbon_weight=i*.005;auto r=optimize_battery(s);check(r.feasible&&verify_battery(s,r),"valid SOC and energy schedule");near(r.objective,exhaustive_battery(s),1e-8,"DP vs exhaustive oracle");check(r.objective<=baseline_battery(s).objective+1e-9,"DP optimal beats no action");auto tamper=r;tamper.objective=std::numeric_limits<double>::quiet_NaN();check(!verify_battery(s,tamper),"reject nonfinite objective");tamper=r;tamper.grid[0]+=1;check(!verify_battery(s,tamper),"reject inconsistent grid");r.soc.back()+=1;check(!verify_battery(s,r),"reject changed final SOC");}
    BatteryInput s;s.load={8,8};s.tariff={.1,.2};s.carbon={.2,.2};s.capacity=2;s.initial_soc=1;s.hard_grid_cap=1;s.max_charge=1;s.max_discharge=1;check(!optimize_battery(s).feasible,"explicit infeasible battery");s.efficiency=0;throws([&]{optimize_battery(s);},"invalid efficiency");
}
void snapshot_test(){
    Matrix x; Vec y;for(int i=0;i<200;i++){Vec row(16);for(int j=0;j<16;j++)row[j]=std::sin(i*.13+j*.2);x.push_back(row);y.push_back(10+3*row[1]+row[4]*row[4]);}
    Ridge ridge;ridge.fit(x,y); GradientBoost boost; BoostConfig bc;bc.trees=15;bc.min_leaf=4;boost.fit(x,y,bc);
    NeuralRegressor neural; NeuralConfig nc;nc.epochs=5;neural.fit(x,y,x,y,nc);
    auto verify=[&](std::string name,const auto& model){std::ostringstream payload;payload<<"APEXGRID-FIT-1 "<<name<<"\n";model.save(payload);std::ostringstream snap;write_snapshot(snap,payload.str());std::istringstream in(snap.str());near(snapshot_forecast(in,x[21]),std::max(0.,model.predict(x[21])),1e-10,"snapshot exact roundtrip "+name);std::string bad=snap.str();bad.back()^=1;std::istringstream corrupt(bad);throws([&]{snapshot_forecast(corrupt,x[21]);},"checksum rejects corruption");std::istringstream short_input(snap.str());throws([&]{snapshot_forecast(short_input,{1,2});},"feature dimension");};
    verify("ridge",ridge);verify("gradient_boost",boost);verify("neural_mlp",neural);
    std::ostringstream p;p<<"APEXGRID-FIT-1 ridge_residual_boost\n";ridge.save(p);boost.save(p);std::ostringstream snap;write_snapshot(snap,p.str());std::istringstream in(snap.str());near(snapshot_forecast(in,x[5]),std::max(0.,ridge.predict(x[5])+boost.predict(x[5])),1e-10,"hybrid snapshot roundtrip");
}
void real_data_test(){
    using namespace std::chrono;
    std::ostringstream csv;csv<<"date,Usage_kWh,ignored\n";auto start=sys_days(year(2018)/January/1);
    // Reverse records deliberately to test timestamp sort.
    for(int i=1600-1;i>=0;--i){auto t=start+minutes(i*15);auto midnight=floor<days>(t);year_month_day d(midnight);auto hour=duration_cast<hours>(t-midnight);auto min=duration_cast<minutes>(t-midnight-hour);csv<<std::setfill('0')<<std::setw(2)<<unsigned(d.day())<<'/'<<std::setw(2)<<unsigned(d.month())<<'/'<<int(d.year())<<' '<<std::setw(2)<<hour.count()<<':'<<std::setw(2)<<min.count()<<','<<i<<",unused\n";}
    std::istringstream input(csv.str());auto m=load_steel_csv(input);check(m.records.size()==1600,"real schema parse");near(m.records.front().usage,0,0,"sort timestamp");near(m.records.back().usage,1599,0,"sort end");
    for(int h:{1,4,16}){auto f=meter_features(m,h);check(!f.x.empty(),"historical feature rows");for(std::size_t i=0;i<f.x.size();++i){check(f.target_times[i]-f.origin_times[i]==h*15,"forecast horizon chronology");check(f.persistence[i]==f.y[i]-h,"past-only persistence");}}
    std::istringstream duplicate(csv.str()+"01/01/2018 00:00,0,unused\n");throws([&]{load_steel_csv(duplicate);},"duplicate interval");
}

}
int main(){try{dataset_test();models_test();flow_test();battery_test();snapshot_test();real_data_test();std::cout<<"PASS "<<checks<<" C++ checks, including chronology, gradient verification, classification, 30 exhaustive flow oracles and 25 exhaustive battery oracles.\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
