#include "apexgrid/engine.hpp"
#include "apexgrid/ml.hpp"
#include "apexgrid/optimization.hpp"
#include "apexgrid/snapshot.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
namespace apex {
namespace {
using Clock=std::chrono::steady_clock;
std::string quote(const std::string&s){std::ostringstream o;o<<'"';for(unsigned char ch:s){switch(ch){case '"':o<<"\\\"";break;case '\\':o<<"\\\\";break;case '\n':o<<"\\n";break;case '\r':o<<"\\r";break;case '\t':o<<"\\t";break;default:if(ch<32)o<<"\\u00"<<std::hex<<std::setw(2)<<std::setfill('0')<<int(ch)<<std::dec;else o<<char(ch);}}o<<'"';return o.str();}
void num(std::ostream&o,double x){if(!std::isfinite(x))throw std::logic_error("nonfinite report value");o<<std::setprecision(10)<<x;}
void boolean(std::ostream&o,bool b){o<<(b?"true":"false");}
void arr(std::ostream&o,const Vec&v){o<<'[';for(std::size_t i=0;i<v.size();++i){if(i)o<<',';num(o,v[i]);}o<<']';}
void metrics(std::ostream&o,const RegressionMetrics&m){o<<"{\"n\":"<<m.n<<",\"mae\":";num(o,m.mae);o<<",\"rmse\":";num(o,m.rmse);o<<",\"bias\":";num(o,m.bias);o<<",\"mape_percent\":";num(o,m.mape);o<<'}';}
void cm(std::ostream&o,const ClassMetrics&m){o<<"{\"tp\":"<<m.tp<<",\"fp\":"<<m.fp<<",\"tn\":"<<m.tn<<",\"fn\":"<<m.fn<<",\"precision\":";num(o,m.precision);o<<",\"recall\":";num(o,m.recall);o<<",\"f1\":";num(o,m.f1);o<<",\"accuracy\":";num(o,m.accuracy);o<<",\"roc_auc\":";num(o,m.auc);o<<'}';}
double ms(Clock::time_point a){return std::chrono::duration<double,std::milli>(Clock::now()-a).count();}
Vec select(const Vec&v,const std::vector<std::size_t>&ids){Vec a;a.reserve(ids.size());for(auto i:ids)a.push_back(v.at(i));return a;}
std::vector<std::size_t> clean(const Dataset&d,const std::vector<std::size_t>&ids){std::vector<std::size_t>x;for(auto i:ids)if(!d.rows[i].fault)x.push_back(i);return x;}
Vec residual(const Vec&y,const Vec&p){Vec r;for(std::size_t i=0;i<y.size();++i)r.push_back(y[i]-p[i]);return r;}
Vec seasonal_all(const Dataset&d){Vec p;p.reserve(d.rows.size());for(auto&r:d.rows)p.push_back(seasonal(r));return p;}
std::vector<std::size_t> slice_days(const Dataset&d,const std::vector<std::size_t>&ids,int low,int high){std::vector<std::size_t>out;for(auto i:ids){int t=d.rows[i].day;if(t>=low&&t<high)out.push_back(i);}return out;}
struct FaultData{Matrix x;std::vector<int> y;Vec resid_score;};
FaultData fault_data(const Dataset&d,const Vec&p,const std::vector<std::size_t>&ids){FaultData f;for(auto i:ids){auto&r=d.rows[i];double error=r.demand-p[i],normalized=error/std::max(20.,p[i]);f.x.push_back({std::abs(error),normalized,std::abs(normalized),r.demand/std::max(20.,r.x[9]),(r.demand-r.x[11])/std::max(20.,r.x[9]),r.temperature,r.occupancy});f.y.push_back(r.fault?1:0);f.resid_score.push_back(std::abs(error));}return f;}
double psi(const Dataset&d,const std::vector<std::size_t>&fit,const std::vector<std::size_t>&hold,std::size_t f){
    Vec train,tr;train.reserve(fit.size());for(auto i:fit)train.push_back(d.rows[i].x[f]);std::sort(train.begin(),train.end());
    for(int k=1;k<10;++k){double v=train[(train.size()-1)*k/10];if(v<train.back()&&(tr.empty()||v>tr.back()))tr.push_back(v);}
    Vec a(tr.size()+1,.5),b(tr.size()+1,.5);
    for(auto i:fit)++a[std::lower_bound(tr.begin(),tr.end(),d.rows[i].x[f])-tr.begin()];
    for(auto i:hold)++b[std::lower_bound(tr.begin(),tr.end(),d.rows[i].x[f])-tr.begin()];
    double sa=std::accumulate(a.begin(),a.end(),0.),sb=std::accumulate(b.begin(),b.end(),0.),score=0;
    for(std::size_t j=0;j<a.size();++j){double x=a[j]/sa,y=b[j]/sb;score+=(y-x)*std::log(y/x);}return score;
}
void sched(std::ostream&o,const ScheduleResult&r){o<<"{\"feasible\":";boolean(o,r.feasible);o<<",\"requested_kwh\":"<<r.requested<<",\"served_kwh\":"<<r.served<<",\"shortfall_kwh\":"<<(r.requested-r.served)<<",\"cost\":";num(o,r.cost);o<<",\"emissions_kg\":";num(o,r.emissions);o<<",\"objective\":";num(o,r.objective);o<<",\"flexible_load\":";arr(o,r.added);o<<",\"combined_load\":";arr(o,r.combined);o<<",\"allocations\":[";for(std::size_t i=0;i<r.allocations.size();++i){if(i)o<<',';auto&a=r.allocations[i];o<<"{\"task\":"<<quote(a.task)<<",\"hour\":"<<a.hour<<",\"kwh\":"<<a.units<<'}';}o<<"]}";}
void bat(std::ostream&o,const BatteryResult&r){o<<"{\"feasible\":";boolean(o,r.feasible);if(r.feasible){o<<",\"cost\":";num(o,r.cost);o<<",\"emissions_kg\":";num(o,r.emissions);o<<",\"objective\":";num(o,r.objective);o<<",\"peak_kw\":";num(o,r.peak);o<<",\"grid_load\":";arr(o,r.grid);o<<",\"state_of_charge\":";arr(o,r.soc);o<<",\"charge\":";arr(o,r.charge);o<<",\"discharge\":";arr(o,r.discharge);}o<<'}';}
void scenario_json(std::ostream&o,Scenario sc){auto start=Clock::now();auto baseline=allocate_earliest(sc.tasks),optimized=allocate_min_cost(sc.tasks);auto input=sc.battery;input.load=baseline.combined;auto base_battery=baseline_battery(input);input.load=optimized.combined;auto battery_opt=optimize_battery(input);o<<"{\"name\":"<<quote(sc.name)<<",\"runtime_ms\":";num(o,ms(start));o<<",\"carbon_weight\":";num(o,sc.tasks.carbon_weight);o<<",\"grid_cap\":";num(o,input.hard_grid_cap);o<<",\"base_load\":";arr(o,sc.tasks.base);o<<",\"tariff\":";arr(o,sc.tasks.tariff);o<<",\"carbon\":";arr(o,sc.tasks.carbon);o<<",\"baseline_schedule\":";sched(o,baseline);o<<",\"optimized_schedule\":";sched(o,optimized);o<<",\"baseline_grid\":";bat(o,base_battery);o<<",\"optimized_grid\":";bat(o,battery_opt);o<<",\"allocation_verified\":";boolean(o,verify_allocation(sc.tasks,optimized));o<<",\"battery_verified\":";boolean(o,battery_opt.feasible&&verify_battery(input,battery_opt));o<<",\"comparison_valid\":";boolean(o,baseline.feasible&&optimized.feasible&&base_battery.feasible&&battery_opt.feasible);o<<'}';}
}
void train_report(const Config&cfg,std::ostream&o,int trees,std::ostream* snapshot){
    auto begin=Clock::now();Dataset d=generate(cfg);Split split=split_chronological(d);auto trainx=features(d,split.train);auto trainy=targets(d,split.train);
    Ridge ridge;auto t0=Clock::now();ridge.fit(trainx,trainy,20);double ridge_ms=ms(t0);GradientBoost boost;BoostConfig bc;bc.trees=trees;bc.seed=cfg.seed;t0=Clock::now();boost.fit(trainx,trainy,bc);double boost_ms=ms(t0);
    // Partition calibration further: selection/early stopping, then a disjoint conformal subset.
    int selection_end=cfg.train_end()+(cfg.calibration_end()-cfg.train_end())/2;
    auto selection_ids=clean(d,slice_days(d,split.calibration,cfg.train_end(),selection_end));
    auto conformal_ids=clean(d,slice_days(d,split.calibration,selection_end,cfg.calibration_end()));
    auto testclean=clean(d,split.test);
    auto vy=targets(d,selection_ids);
    NeuralRegressor neural;NeuralConfig nc;nc.seed=cfg.seed;t0=Clock::now();neural.fit(trainx,trainy,features(d,selection_ids),vy,nc);double neural_ms=ms(t0);
    GradientBoost hybrid;BoostConfig hc=bc;hc.trees=std::max(20,trees/2);auto train_residual=residual(trainy,ridge.predict(trainx));t0=Clock::now();hybrid.fit(trainx,train_residual,hc);double hybrid_ms=ms(t0);
    Matrix whole;whole.reserve(d.rows.size());for(auto&r:d.rows)whole.push_back(r.x);
    const auto pseason=seasonal_all(d),pridge=ridge.predict(whole),pboost=boost.predict(whole),pneural=neural.predict(whole);
    auto phyb=hybrid.predict(whole);for(std::size_t i=0;i<phyb.size();++i)phyb[i]+=pridge[i];
    std::vector<std::string> names={"seasonal","ridge","gradient_boost","ridge_residual_boost","neural_mlp"};std::vector<const Vec*> preds={&pseason,&pridge,&pboost,&phyb,&pneural};
    Vec train_times={0,ridge_ms,boost_ms,ridge_ms+hybrid_ms,neural_ms};
    std::vector<RegressionMetrics> vm,tm,tmall;for(auto*p:preds){vm.push_back(regression_metrics(vy,select(*p,selection_ids)));tm.push_back(regression_metrics(targets(d,testclean),select(*p,testclean)));tmall.push_back(regression_metrics(targets(d,split.test),select(*p,split.test)));}
    int chosen=int(std::min_element(vm.begin(),vm.end(),[](auto&a,auto&b){return a.mae<b.mae;})-vm.begin());const Vec&p=*preds[chosen];
    if(snapshot){std::ostringstream model;model<<"APEXGRID-FIT-1 "<<names[chosen]<<"\n";if(chosen==1)ridge.save(model);else if(chosen==2)boost.save(model);else if(chosen==3){ridge.save(model);hybrid.save(model);}else if(chosen==4)neural.save(model);write_snapshot(*snapshot,model.str());}

    double radius=conformal_radius(residual(targets(d,conformal_ids),select(p,conformal_ids)),.10);auto cov=coverage(targets(d,testclean),select(p,testclean),radius);auto covall=coverage(targets(d,split.test),select(p,split.test),radius);
    int mid=(cfg.train_end()+cfg.calibration_end())/2;
    auto fitids=slice_days(d,split.calibration,cfg.train_end(),mid),threshids=slice_days(d,split.calibration,mid,cfg.calibration_end());
    auto faultfit=fault_data(d,p,fitids),faultcal=fault_data(d,p,threshids),faulttest=fault_data(d,p,split.test);
    IsolationForest forest;t0=Clock::now();forest.fit(faultfit.x,80,256,cfg.seed);double if_ms=ms(t0);
    auto fc=forest.score(faultcal.x),ft=forest.score(faulttest.x);double if_threshold=quantile(fc,.95);
    Logistic lr;t0=Clock::now();lr.fit(faultfit.x,faultfit.y,340,.075,.001);double lr_ms=ms(t0);auto lc=lr.score(faultcal.x),lt=lr.score(faulttest.x);double lr_threshold=choose_f1_threshold(faultcal.y,lc);
    double res_threshold=quantile(faultcal.resid_score,.95);
    auto rm=classification_metrics(faulttest.y,faulttest.resid_score,res_threshold),im=classification_metrics(faulttest.y,ft,if_threshold),lm=classification_metrics(faulttest.y,lt,lr_threshold);
    auto profiles=load_profiles(d);auto cl=kmeans(profiles,3,cfg.seed);
    auto selection=cfg.days-2;
    o<<"{\"schema_version\":1,\"project\":\"ApexGridAI\",\"data_kind\":\"deterministic synthetic building telemetry; no real facilities\",\"seed\":"<<cfg.seed<<",\"dataset\":{\"buildings\":"<<cfg.buildings<<",\"days\":"<<cfg.days<<",\"rows\":"<<d.rows.size()<<",\"train\":"<<split.train.size()<<",\"calibration\":"<<split.calibration.size()<<",\"test\":"<<split.test.size()<<",\"selection_normal_rows\":"<<selection_ids.size()<<",\"conformal_normal_rows\":"<<conformal_ids.size()<<",\"normal_test\":"<<testclean.size()<<",\"train_end_day_exclusive\":"<<cfg.train_end()<<",\"validation_end_day_exclusive\":"<<cfg.calibration_end()<<",\"forecast_horizon\":\"conditional hour-level forecast using previous-day/week measured history and synthetic known scenario weather/occupancy\",\"fault_fit_rows\":"<<faultfit.x.size()<<",\"fault_threshold_rows\":"<<faultcal.x.size()<<",\"fault_test_rows\":"<<faulttest.x.size()<<",\"test_fault_rows\":"<<std::count(faulttest.y.begin(),faulttest.y.end(),1)<<"},\"models\":[";
    for(std::size_t i=0;i<names.size();++i){if(i)o<<',';o<<"{\"name\":"<<quote(names[i])<<",\"calibration_normal\":";metrics(o,vm[i]);o<<",\"holdout_normal\":";metrics(o,tm[i]);o<<",\"holdout_all\":";metrics(o,tmall[i]);o<<",\"train_ms\":";num(o,train_times[i]);o<<'}';}
    o<<"],\"selected_model\":"<<quote(names[chosen])<<",\"selection_policy\":\"lowest MAE on first half calibration normal rows; neural early stopping also uses selection rows; later calibration half reserved for conformal radius; no holdout selection\",\"boost_trees\":"<<boost.size()<<",\"feature_importance\":[";
    auto gains=boost.importance();for(std::size_t j=0;j<gains.size();++j){if(j)o<<',';o<<"{\"feature\":"<<quote(d.features[j])<<",\"gain_fraction\":";num(o,gains[j]);o<<'}';}
    o<<"],\"neural\":{\"parameters\":"<<neural.parameters()<<",\"best_epoch\":"<<neural.best_epoch()<<",\"gradient_check_max_abs\":";num(o,neural_gradient_check());o<<",\"history\":[";for(std::size_t i=0;i<neural.history().size();++i){if(i)o<<',';auto&e=neural.history()[i];o<<"{\"epoch\":"<<e.epoch<<",\"normalized_train_mse\":";num(o,e.train_mse);o<<",\"validation_mae_kw\":";num(o,e.validation_mae);o<<'}';}o<<"]},\"uncertainty\":{\"method\":\"split conformal absolute residual radius on disjoint later normal calibration rows; time-series coverage is empirical\",\"nominal\":0.9,\"radius_kw\":";num(o,radius);o<<",\"holdout_normal_coverage\":";num(o,cov.fraction);o<<",\"holdout_all_coverage\":";num(o,covall.fraction);o<<",\"mean_width_kw\":";num(o,cov.width);o<<"},\"fault_detection\":[";
    std::vector<std::string> fn={"absolute_residual","isolation_forest","weighted_logistic"};std::vector<ClassMetrics> fm={rm,im,lm};Vec thresholds={res_threshold,if_threshold,lr_threshold},durations={0,if_ms,lr_ms};
    for(int i=0;i<3;++i){if(i)o<<',';o<<"{\"name\":"<<quote(fn[i])<<",\"threshold\":";num(o,thresholds[i]);o<<",\"fit_ms\":";num(o,durations[i]);o<<",\"holdout\":";cm(o,fm[i]);o<<'}';}
    o<<"],\"fault_policy\":\"forecast residual features use observed demand only for after-observation fault diagnosis. Isolation forest fits unlabeled first calibration half; quantile thresholds on second half. Logistic fits simulated labels first half, chooses F1 threshold second half. Only final metrics use holdout.\",\"clustering\":{\"k\":3,\"iterations\":"<<cl.iterations<<",\"inertia\":";num(o,cl.inertia);o<<",\"silhouette\":";num(o,cl.silhouette);o<<",\"method\":\"standardized k-means++ on train-only building load shape summaries\",\"buildings\":[";
    for(std::size_t b=0;b<d.buildings.size();++b){if(b)o<<',';auto&v=d.buildings[b];o<<"{\"id\":"<<b<<",\"name\":"<<quote(v.name)<<",\"cluster\":"<<cl.labels[b]<<",\"area_m2\":";num(o,v.square_meters);o<<",\"profile\":";arr(o,profiles[b]);o<<'}';}
    o<<"]},\"feature_drift\":[";for(std::size_t f=0;f<d.features.size();++f){if(f)o<<',';o<<"{\"feature\":"<<quote(d.features[f])<<",\"psi\":";num(o,psi(d,split.train,split.test,f));o<<'}';}
    o<<"],\"building_metrics\":[";for(int b=0;b<cfg.buildings;++b){if(b)o<<',';std::vector<std::size_t> ids;int faults=0;for(auto i:split.test)if(d.rows[i].building==b){if(d.rows[i].fault)faults++;else ids.push_back(i);}auto yy=targets(d,ids),pp=select(p,ids),bb=select(pseason,ids);o<<"{\"building\":"<<b<<",\"selected\":";metrics(o,regression_metrics(yy,pp));o<<",\"seasonal\":";metrics(o,regression_metrics(yy,bb));o<<",\"fault_rows\":"<<faults<<",\"normal_coverage\":";num(o,coverage(yy,pp,radius).fraction);o<<'}';}
    o<<"],\"forecast_samples\":[";
    bool first=true;for(std::size_t i=0;i<d.rows.size();++i){auto&r=d.rows[i];if(r.day<selection)continue;if(!first)o<<',';first=false;double err=std::abs(r.demand-p[i]);o<<"{\"building\":"<<r.building<<",\"day\":"<<r.day<<",\"hour\":"<<r.hour<<",\"actual_kw\":";num(o,r.demand);o<<",\"forecast_kw\":";num(o,p[i]);o<<",\"lower_kw\":";num(o,p[i]-radius);o<<",\"upper_kw\":";num(o,p[i]+radius);o<<",\"fault_truth\":";boolean(o,r.fault);o<<",\"residual_flag\":";boolean(o,err>=res_threshold);o<<",\"temperature\":";num(o,r.temperature);o<<'}';}
    o<<"],\"example_prediction_input\":{";auto sample=split.test.front();o<<"\"building\":"<<d.rows[sample].building<<",\"day\":"<<d.rows[sample].day<<",\"hour\":"<<d.rows[sample].hour<<",\"features\":";arr(o,d.rows[sample].x);o<<",\"expected_prediction_kw\":";num(o,std::max(0.,p[sample]));o<<"},\"feature_names\":[";for(std::size_t f=0;f<d.features.size();++f){if(f)o<<',';o<<quote(d.features[f]);}
    o<<"],\"scenarios\":[";
    std::vector<std::string> scenarios={"cost","carbon","peak","tight"};for(std::size_t i=0;i<scenarios.size();++i){if(i)o<<',';scenario_json(o,make_scenario(d,p,cfg.days-1,scenarios[i]));}
    o<<"],\"training_runtime_ms\":";num(o,ms(begin));o<<",\"caveats\":[\"All data and faults come from a deterministic simulator, not real buildings.\",\"Known exogenous scenario inputs and historical lags make this a conditional forecast; real weather predictions introduce error.\",\"Calibration normal labels are simulator knowledge, not automatically available in real operations.\",\"Optimization is a discrete advisory scenario, not a dispatch command. No real system is controlled.\",\"Timing is measured on this environment and may vary.\"]}\n";
}
void simulation_report(const Config&cfg,const std::string&scenario,int day,std::ostream&o,double carbon_weight,double grid_cap){
    auto d=generate(cfg);if(day<cfg.warmup||day>=cfg.days)throw std::invalid_argument("day range");auto p=seasonal_all(d);auto sc=make_scenario(d,p,day,scenario);
    if(carbon_weight>=0){if(carbon_weight>2||!std::isfinite(carbon_weight))throw std::invalid_argument("carbon weight 0–2");sc.tasks.carbon_weight=sc.battery.carbon_weight=carbon_weight;}
    if(grid_cap>0){if(grid_cap>1e6||!std::isfinite(grid_cap))throw std::invalid_argument("grid cap");sc.battery.hard_grid_cap=grid_cap;}
    o<<"{\"data_kind\":\"synthetic\",\"forecast\":\"seasonal baseline for live what-if\",\"day\":"<<day<<",\"scenario\":";scenario_json(o,std::move(sc));o<<"}\n";
}
}
