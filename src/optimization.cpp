#include "apexgrid/optimization.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>
#include <map>
#include <numeric>
#include <set>
namespace apex {
namespace {
void validate_vec(const Vec&v,std::size_t n,const char*name){if(v.size()!=n)throw std::invalid_argument(name);for(double x:v)if(!std::isfinite(x)||x<0||x>1e9)throw std::invalid_argument(name);}
void valid_schedule(const ScheduleInput&s){
    auto n=s.base.size();if(n<1||n>168||s.tasks.size()>500||s.capacity.size()!=n||!std::isfinite(s.carbon_weight)||s.carbon_weight<0||s.carbon_weight>1e5)throw std::invalid_argument("schedule bounds");
    validate_vec(s.base,n,"base");validate_vec(s.tariff,n,"tariff");validate_vec(s.carbon,n,"carbon");for(std::size_t h=0;h<n;++h)if(s.tariff[h]+s.carbon_weight*s.carbon[h]>1e6)throw std::invalid_argument("weighted slot cost exceeds fixed-point range");std::set<std::string>ids;
    for(int c:s.capacity)if(c<0||c>100000)throw std::invalid_argument("slot capacity");
    for(auto&t:s.tasks){if(t.id.empty()||t.id.size()>100||!ids.insert(t.id).second||t.earliest<0||t.deadline<=t.earliest||t.deadline>int(n)||t.units<1||t.units>10000||t.max_per_hour<1||t.max_per_hour>10000)throw std::invalid_argument("task bounds");}
}
void finish_schedule(const ScheduleInput&s,ScheduleResult&o){
    o.requested=0;for(auto&t:s.tasks)o.requested+=t.units;
    o.added.assign(s.base.size(),0);o.served=0;for(auto&a:o.allocations){o.added.at(a.hour)+=a.units;o.served+=a.units;}
    o.combined=s.base;o.cost=0;o.emissions=0;for(std::size_t h=0;h<s.base.size();++h){o.combined[h]+=o.added[h];o.cost+=o.combined[h]*s.tariff[h];o.emissions+=o.combined[h]*s.carbon[h];}
    o.feasible=o.served==o.requested;o.objective=o.cost+s.carbon_weight*o.emissions;
}
struct Edge{int to,rev,cap,original;long long cost;};
struct Flow{
    std::vector<std::vector<Edge>>g;
    explicit Flow(int n):g(n){}
    int add(int u,int v,int capacity,long long cost){int i=int(g[u].size()),j=int(g[v].size());g[u].push_back({v,j,capacity,capacity,cost});g[v].push_back({u,i,0,0,-cost});return i;}
    int solve(int src,int dst,int desired){
        const long long INF=std::numeric_limits<long long>::max()/8;int flow=0;std::vector<long long>pot(g.size(),0);int n=int(g.size());
        while(flow<desired){
            std::vector<long long>dist(n,INF);std::vector<int>prev(n,-1),pe(n,-1);
            using Q=std::pair<long long,int>;std::priority_queue<Q,std::vector<Q>,std::greater<Q>>pq;dist[src]=0;pq.push({0,src});
            while(!pq.empty()){auto [du,u]=pq.top();pq.pop();if(du!=dist[u])continue;
                for(int i=0;i<int(g[u].size());++i){auto&e=g[u][i];if(e.cap<=0)continue;long long w=e.cost+pot[u]-pot[e.to];if(w<0)throw std::logic_error("negative reduced edge cost");if(dist[e.to]>du+w){dist[e.to]=du+w;prev[e.to]=u;pe[e.to]=i;pq.push({dist[e.to],e.to});}}}
            if(prev[dst]<0)break;
            for(int i=0;i<n;++i)if(dist[i]<INF)pot[i]+=dist[i];
            int send=desired-flow;for(int v=dst;v!=src;v=prev[v])send=std::min(send,g[prev[v]][pe[v]].cap);
            for(int v=dst;v!=src;v=prev[v]){auto&e=g[prev[v]][pe[v]];e.cap-=send;g[v][e.rev].cap+=send;}flow+=send;
        }
        return flow;
    }
};
void valid_battery(const BatteryInput&s){auto n=s.load.size();if(n<1||n>168||s.capacity<1||s.capacity>1000||s.initial_soc<0||s.initial_soc>s.capacity||s.max_charge<0||s.max_charge>1000||s.max_discharge<0||s.max_discharge>1000||!std::isfinite(s.efficiency)||s.efficiency<=0||s.efficiency>1||!std::isfinite(s.carbon_weight)||s.carbon_weight<0||!std::isfinite(s.hard_grid_cap)||s.hard_grid_cap<0||!std::isfinite(s.peak_target)||s.peak_target<0||!std::isfinite(s.peak_weight)||s.peak_weight<0)throw std::invalid_argument("battery bounds");validate_vec(s.load,n,"load");validate_vec(s.tariff,n,"tariff");validate_vec(s.carbon,n,"carbon");}
double hour_cost(const BatteryInput&s,int h,double grid){double peak=std::max(0.,grid-s.peak_target);return grid*(s.tariff[h]+s.carbon_weight*s.carbon[h])+s.peak_weight*peak*peak;}
bool delta_grid(const BatteryInput&s,int h,int delta,double&g){g=s.load[h]+(delta>=0?delta/s.efficiency:delta*s.efficiency);return g>=-1e-9&&(!s.hard_grid_cap||g<=s.hard_grid_cap+1e-9);}
void finish_battery(const BatteryInput&s,BatteryResult&r){r.cost=0;r.emissions=0;r.objective=0;r.peak=0;for(std::size_t h=0;h<r.grid.size();++h){r.cost+=r.grid[h]*s.tariff[h];r.emissions+=r.grid[h]*s.carbon[h];r.objective+=hour_cost(s,int(h),r.grid[h]);r.peak=std::max(r.peak,r.grid[h]);}}
}
ScheduleResult allocate_earliest(const ScheduleInput&s){valid_schedule(s);ScheduleResult r;auto remaining=s.capacity;auto tasks=s.tasks;std::stable_sort(tasks.begin(),tasks.end(),[](auto&a,auto&b){return a.deadline<b.deadline;});for(auto&t:tasks){int u=t.units;for(int h=t.earliest;h<t.deadline&&u>0;++h){int n=std::min({u,t.max_per_hour,remaining[h]});if(n>0){r.allocations.push_back({t.id,h,n});remaining[h]-=n;u-=n;}}}finish_schedule(s,r);return r;}
ScheduleResult allocate_min_cost(const ScheduleInput&s){valid_schedule(s);int t=int(s.tasks.size()),h=int(s.base.size()),src=0,first=1,slots=first+t,dst=slots+h;Flow net(dst+1);
    struct Ref {int task,hour,node,edge;};std::vector<Ref>refs;int requested=0;for(int i=0;i<t;++i){auto&a=s.tasks[i];requested+=a.units;net.add(src,first+i,a.units,0);for(int hour=a.earliest;hour<a.deadline;++hour){auto cost=std::llround(100000*(s.tariff[hour]+s.carbon_weight*s.carbon[hour]));int e=net.add(first+i,slots+hour,a.max_per_hour,cost);refs.push_back({i,hour,first+i,e});}}
    for(int j=0;j<h;++j)net.add(slots+j,dst,s.capacity[j],0);
    int actual=net.solve(src,dst,requested);ScheduleResult r;for(auto&ref:refs){auto&e=net.g[ref.node][ref.edge];int amt=e.original-e.cap;if(amt>0)r.allocations.push_back({s.tasks[ref.task].id,ref.hour,amt});}finish_schedule(s,r);if(r.served!=actual||!verify_allocation(s,r))throw std::logic_error("flow verification");return r;}
bool verify_allocation(const ScheduleInput&s,const ScheduleResult&r){std::map<std::string,FlexibleTask>by;for(auto&t:s.tasks)by[t.id]=t;std::map<std::string,int>tot;std::map<std::pair<std::string,int>,int>at;std::vector<int>hours(s.base.size());int served=0,req=0;for(auto&t:s.tasks)req+=t.units;
    for(auto&a:r.allocations){auto i=by.find(a.task);if(i==by.end()||a.units<=0||a.hour<i->second.earliest||a.hour>=i->second.deadline)return false;tot[a.task]+=a.units;if(tot[a.task]>i->second.units)return false;at[{a.task,a.hour}]+=a.units;if(at[{a.task,a.hour}]>i->second.max_per_hour)return false;hours[a.hour]+=a.units;if(hours[a.hour]>s.capacity[a.hour])return false;served+=a.units;}
    if(r.requested!=req||r.served!=served||r.feasible!=(served==req)||r.added.size()!=hours.size()||r.combined.size()!=hours.size())return false;
    for(std::size_t h=0;h<hours.size();++h){if(!std::isfinite(r.added[h])||!std::isfinite(r.combined[h])||std::abs(r.added[h]-hours[h])>1e-6||std::abs(r.combined[h]-s.base[h]-hours[h])>1e-6)return false;}
    double cost=0,emissions=0;for(std::size_t h=0;h<hours.size();++h){cost+=r.combined[h]*s.tariff[h];emissions+=r.combined[h]*s.carbon[h];}
    auto close=[](double a,double b){return std::isfinite(a)&&std::abs(a-b)<=1e-7*std::max(1.,std::abs(b));};
    return close(r.cost,cost)&&close(r.emissions,emissions)&&close(r.objective,cost+s.carbon_weight*emissions);}
BatteryResult baseline_battery(const BatteryInput&s){valid_battery(s);BatteryResult r;r.soc.assign(s.load.size()+1,s.initial_soc);r.grid=s.load;r.charge.assign(s.load.size(),0);r.discharge.assign(s.load.size(),0);r.feasible=true;for(double g:r.grid)if(s.hard_grid_cap&&g>s.hard_grid_cap+1e-9)r.feasible=false;finish_battery(s,r);return r;}
BatteryResult optimize_battery(const BatteryInput&s){valid_battery(s);int H=int(s.load.size()),C=s.capacity;const double INF=std::numeric_limits<double>::infinity();Matrix dp(H+1,Vec(C+1,INF));std::vector<std::vector<int>>prev(H+1,std::vector<int>(C+1,-1));dp[0][s.initial_soc]=0;
    for(int h=0;h<H;++h)for(int a=0;a<=C;++a)if(std::isfinite(dp[h][a]))for(int b=std::max(0,a-s.max_discharge);b<=std::min(C,a+s.max_charge);++b){double grid;if(!delta_grid(s,h,b-a,grid))continue;double cost=dp[h][a]+hour_cost(s,h,grid);if(cost+1e-9<dp[h+1][b]){dp[h+1][b]=cost;prev[h+1][b]=a;}}
    BatteryResult r;if(!std::isfinite(dp[H][s.initial_soc]))return r;r.feasible=true;r.soc.assign(H+1,0);r.grid.assign(H,0);r.charge.assign(H,0);r.discharge.assign(H,0);int st=s.initial_soc;r.soc[H]=st;
    for(int h=H;h>0;--h){int before=prev[h][st];if(before<0)throw std::logic_error("battery backtrack");r.soc[h-1]=before;int delta=st-before;double grid;if(!delta_grid(s,h-1,delta,grid))throw std::logic_error("battery grid backtrack");r.grid[h-1]=grid;r.charge[h-1]=delta>0?delta/s.efficiency:0;r.discharge[h-1]=delta<0?-delta*s.efficiency:0;st=before;}
    finish_battery(s,r);if(!verify_battery(s,r)||std::abs(r.objective-dp[H][s.initial_soc])>1e-5*std::max(1.,std::abs(r.objective)))throw std::logic_error("battery solution verification");return r;}
bool verify_battery(const BatteryInput&s,const BatteryResult&r){if(!r.feasible)return false;auto n=s.load.size();if(r.soc.size()!=n+1||r.grid.size()!=n||r.charge.size()!=n||r.discharge.size()!=n||std::abs(r.soc.front()-s.initial_soc)>1e-6||std::abs(r.soc.back()-s.initial_soc)>1e-6)return false;
    for(double v:r.soc)if(!std::isfinite(v)||std::abs(v-std::round(v))>1e-6)return false;
    for(std::size_t h=0;h<n;++h){if(!std::isfinite(r.grid[h])||!std::isfinite(r.charge[h])||!std::isfinite(r.discharge[h]))return false;double delta=r.soc[h+1]-r.soc[h];if(r.soc[h]<-1e-6||r.soc[h]>s.capacity+1e-6||delta>s.max_charge+1e-6||delta<-s.max_discharge-1e-6||r.charge[h]<-1e-6||r.discharge[h]<-1e-6||(r.charge[h]>1e-6&&r.discharge[h]>1e-6))return false;
        if(std::abs(delta-(r.charge[h]*s.efficiency-r.discharge[h]/s.efficiency))>1e-6||std::abs(r.grid[h]-s.load[h]-r.charge[h]+r.discharge[h])>1e-6||r.grid[h]<-1e-6||(s.hard_grid_cap&&r.grid[h]>s.hard_grid_cap+1e-6))return false;}
    double cost=0,emissions=0,objective=0,peak=0;for(std::size_t h=0;h<n;++h){cost+=r.grid[h]*s.tariff[h];emissions+=r.grid[h]*s.carbon[h];objective+=hour_cost(s,int(h),r.grid[h]);peak=std::max(peak,r.grid[h]);}
    auto close=[](double a,double b){return std::isfinite(a)&&std::abs(a-b)<=1e-7*std::max(1.,std::abs(b));};
    return close(r.cost,cost)&&close(r.emissions,emissions)&&close(r.objective,objective)&&close(r.peak,peak);}
Scenario make_scenario(const Dataset&d,const Vec&forecast,int day,std::string name){
    if(name!="cost"&&name!="carbon"&&name!="peak"&&name!="tight")throw std::invalid_argument("scenario cost/carbon/peak/tight");
    if(forecast.size()!=d.rows.size())throw std::invalid_argument("forecast rows");
    Scenario sc;sc.name=name;auto&s=sc.tasks;s.base.assign(24,0);s.tariff.assign(24,0);s.carbon.assign(24,0);std::vector<int>counts(24);
    for(std::size_t i=0;i<d.rows.size();++i){auto&r=d.rows[i];if(r.day==day){s.base[r.hour]+=std::max(0.,forecast[i]);s.tariff[r.hour]+=r.tariff;s.carbon[r.hour]+=r.carbon;counts[r.hour]++;}}
    for(int h=0;h<24;++h){if(!counts[h])throw std::invalid_argument("day not in dataset");s.tariff[h]/=counts[h];s.carbon[h]/=counts[h];}
    double mean=std::accumulate(s.base.begin(),s.base.end(),0.)/24;
    s.carbon_weight=name=="carbon"?.35:.0;s.capacity.assign(24,30+2*d.config.buildings);
    for(int h=0;h<24;++h){if(name=="peak")s.capacity[h]=std::max(0,std::min(90,int(mean*1.02-s.base[h])));if(name=="tight")s.capacity[h]=2;}
    for(int b=0;b<d.config.buildings;++b){s.tasks.push_back({"EV-"+std::to_string(b),b,0,8,12+b%6,5});s.tasks.push_back({"HVAC-"+std::to_string(b),b,8,18,8+b%5,4});s.tasks.push_back({"Pump-"+std::to_string(b),b,12,24,9+b%4,4});}
    auto& bat=sc.battery;bat.tariff=s.tariff;bat.carbon=s.carbon;bat.carbon_weight=s.carbon_weight;bat.capacity=100+10*d.config.buildings;bat.initial_soc=bat.capacity/2;bat.max_charge=bat.max_discharge=40;bat.peak_target=mean;bat.peak_weight=name=="peak"?.003:0;return sc;}
}
