#include "apexgrid/ml.hpp"
#include "apexgrid/serialization.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <functional>
namespace apex {
static void check_matrix(const Matrix& x){
    if(x.empty()||x.front().empty())throw std::invalid_argument("empty feature matrix");
    for(const auto& r:x){if(r.size()!=x.front().size())throw std::invalid_argument("ragged features");for(double v:r)if(!std::isfinite(v))throw std::invalid_argument("nonfinite feature");}
}
static void check_target(const Matrix&x,const Vec&y){check_matrix(x);if(y.size()!=x.size())throw std::invalid_argument("target length");for(double v:y)if(!std::isfinite(v))throw std::invalid_argument("nonfinite target");}
void Scaler::fit(const Matrix&x){check_matrix(x);const auto p=x[0].size();mean.assign(p,0);scale.assign(p,0);
    for(auto&r:x)for(std::size_t j=0;j<p;++j)mean[j]+=r[j]/x.size();
    for(auto&r:x)for(std::size_t j=0;j<p;++j)scale[j]+=(r[j]-mean[j])*(r[j]-mean[j])/x.size();
    for(double&v:scale){v=std::sqrt(v);if(v<1e-9)v=1;}}
Vec Scaler::transform(const Vec&x)const{if(x.size()!=mean.size())throw std::invalid_argument("feature count");Vec r(x.size());for(std::size_t j=0;j<x.size();++j){if(!std::isfinite(x[j]))throw std::invalid_argument("nonfinite prediction feature");r[j]=(x[j]-mean[j])/scale[j];}return r;}
RegressionMetrics regression_metrics(const Vec&y,const Vec&p){if(y.empty()||y.size()!=p.size())throw std::invalid_argument("metric length");RegressionMetrics m;m.n=y.size();
    for(std::size_t i=0;i<y.size();++i){if(!std::isfinite(y[i])||!std::isfinite(p[i]))throw std::invalid_argument("metric nonfinite");double e=p[i]-y[i];m.mae+=std::abs(e);m.rmse+=e*e;m.bias+=e;m.mape+=std::abs(e)/std::max(1e-9,std::abs(y[i]));}
    m.mae/=m.n;m.rmse=std::sqrt(m.rmse/m.n);m.bias/=m.n;m.mape=100*m.mape/m.n;return m;}
double quantile(Vec a,double q){if(a.empty()||q<0||q>1||!std::isfinite(q))throw std::invalid_argument("quantile");for(double x:a)if(!std::isfinite(x))throw std::invalid_argument("quantile nonfinite");std::sort(a.begin(),a.end());double t=q*(a.size()-1);auto i=std::size_t(t);return i+1<a.size()?a[i]+(t-i)*(a[i+1]-a[i]):a[i];}
double conformal_radius(const Vec&r,double alpha){if(r.empty()||alpha<=0||alpha>=1)throw std::invalid_argument("conformal");Vec a;for(double x:r){if(!std::isfinite(x))throw std::invalid_argument("conformal nonfinite");a.push_back(std::abs(x));}std::sort(a.begin(),a.end());auto k=std::min(a.size(),std::size_t(std::ceil((a.size()+1)*(1-alpha))));return a[k-1];}
Coverage coverage(const Vec&y,const Vec&p,double r){if(y.empty()||y.size()!=p.size()||!std::isfinite(r)||r<0)throw std::invalid_argument("coverage");std::size_t hit=0;for(std::size_t i=0;i<y.size();++i)hit+=std::abs(y[i]-p[i])<=r;return {double(hit)/y.size(),2*r,y.size()};}
void Ridge::fit(const Matrix&x,const Vec&y,double l){check_target(x,y);if(!std::isfinite(l)||l<=0)throw std::invalid_argument("positive ridge penalty");scaler_.fit(x);auto p=x[0].size();Matrix a(p,Vec(p+1,0));
    intercept_=std::accumulate(y.begin(),y.end(),0.)/y.size();
    for(std::size_t i=0;i<x.size();++i){auto z=scaler_.transform(x[i]);for(std::size_t j=0;j<p;++j){a[j][p]+=z[j]*(y[i]-intercept_);for(std::size_t k=0;k<p;++k)a[j][k]+=z[j]*z[k];}}
    for(std::size_t j=0;j<p;++j)a[j][j]+=l;
    for(std::size_t j=0;j<p;++j){auto pivot=j;for(std::size_t k=j+1;k<p;++k)if(std::abs(a[k][j])>std::abs(a[pivot][j]))pivot=k;std::swap(a[pivot],a[j]);if(std::abs(a[j][j])<1e-12)throw std::runtime_error("singular ridge");double den=a[j][j];for(std::size_t k=j;k<=p;++k)a[j][k]/=den;for(std::size_t r=0;r<p;++r)if(r!=j){double f=a[r][j];for(std::size_t k=j;k<=p;++k)a[r][k]-=f*a[j][k];}}
    weights_.resize(p);for(std::size_t j=0;j<p;++j)weights_[j]=a[j][p];}
double Ridge::predict(const Vec&x)const{if(weights_.empty())throw std::logic_error("ridge not fit");auto z=scaler_.transform(x);return std::inner_product(weights_.begin(),weights_.end(),z.begin(),intercept_);}
Vec Ridge::predict(const Matrix&x)const{Vec p;p.reserve(x.size());for(auto&r:x)p.push_back(predict(r));return p;}
void Ridge::save(std::ostream&o)const{if(weights_.empty())throw std::logic_error("ridge not fit");o<<"RIDGE1 "<<weights_.size()<<" "<<std::setprecision(17)<<intercept_<<"\n";serial::vec(o,scaler_.mean);serial::vec(o,scaler_.scale);serial::vec(o,weights_);}
Ridge Ridge::load(std::istream&i){serial::expect(i,"RIDGE1");int p=serial::count(i,1,128);Ridge r;r.intercept_=serial::number(i);r.scaler_.mean=serial::vec(i,p);r.scaler_.scale=serial::vec(i,p);serial::scale_valid(r.scaler_.scale);r.weights_=serial::vec(i,p);return r;}

double GradientBoost::Tree::predict(const Vec&x)const{int n=0;for(;;){auto&a=nodes.at(n);if(a.feature<0)return a.value;n=x.at(a.feature)<=a.cut?a.left:a.right;}}
void GradientBoost::fit(const Matrix&x,const Vec&y,const BoostConfig&c){
    check_target(x,y);if(c.trees<1||c.trees>500||c.depth<1||c.depth>8||c.bins<4||c.bins>100||c.min_leaf<1||c.learning_rate<=0||c.learning_rate>1||c.subsample<=0||c.subsample>1)throw std::invalid_argument("boost config");
    const auto p=x[0].size(),n=x.size(); rate_=c.learning_rate;trees_.clear();gains_.assign(p,0);intercept_=std::accumulate(y.begin(),y.end(),0.)/n;Vec predictions(n,intercept_),res(n);std::mt19937 rng(c.seed);
    std::vector<Vec> cuts(p);
    for(std::size_t f=0;f<p;++f){Vec vals;vals.reserve(n);for(auto&r:x)vals.push_back(r[f]);std::sort(vals.begin(),vals.end());for(int k=1;k<c.bins;++k){double v=vals[(n-1)*k/c.bins];if(v<vals.back()&&(cuts[f].empty()||v>cuts[f].back()))cuts[f].push_back(v);}}
    std::vector<std::vector<unsigned short>> bins(n,std::vector<unsigned short>(p));
    for(std::size_t i=0;i<n;++i)for(std::size_t f=0;f<p;++f)bins[i][f]=static_cast<unsigned short>(std::lower_bound(cuts[f].begin(),cuts[f].end(),x[i][f])-cuts[f].begin());
    std::vector<std::size_t> all(n);std::iota(all.begin(),all.end(),0);
    for(int iter=0;iter<c.trees;++iter){
        for(std::size_t i=0;i<n;++i)res[i]=y[i]-predictions[i];
        auto sel=all;std::shuffle(sel.begin(),sel.end(),rng);sel.resize(std::max<std::size_t>(1,std::size_t(n*c.subsample)));Tree t;
        std::function<int(const std::vector<std::size_t>&,int)> build=[&](const auto&idx,int depth){
            double sum=0,sq=0;for(auto i:idx){sum+=res[i];sq+=res[i]*res[i];}const double value=sum/idx.size();int node=int(t.nodes.size());t.nodes.push_back({-1,-1,-1,0,value});
            if(depth>=c.depth||idx.size()<std::size_t(2*c.min_leaf))return node;
            double parent=sq-sum*sum/idx.size(),best=0;int bf=-1,bb=-1;
            for(std::size_t f=0;f<p;++f){if(cuts[f].empty())continue;std::vector<int> cnt(cuts[f].size()+1);Vec s(cnt.size()),q(cnt.size());
                for(auto i:idx){int bin=bins[i][f];++cnt[bin];s[bin]+=res[i];q[bin]+=res[i]*res[i];}
                int left=0;double ls=0,lq=0;for(std::size_t k=0;k<cuts[f].size();++k){left+=cnt[k];ls+=s[k];lq+=q[k];int right=int(idx.size())-left;if(left<c.min_leaf||right<c.min_leaf)continue;double rs=sum-ls,rq=sq-lq;double gain=parent-(lq-ls*ls/left)-(rq-rs*rs/right);if(gain>best+1e-10){best=gain;bf=int(f);bb=int(k);}}}
            if(bf<0)return node;
            std::vector<std::size_t> l,r;l.reserve(idx.size());r.reserve(idx.size());for(auto i:idx)(bins[i][bf]<=bb?l:r).push_back(i);
            if(l.empty()||r.empty())return node;
            gains_[bf]+=best;int li=build(l,depth+1),ri=build(r,depth+1);t.nodes[node]={bf,li,ri,cuts[bf][bb],value};return node;};
        build(sel,0);for(std::size_t i=0;i<n;++i)predictions[i]+=rate_*t.predict(x[i]);trees_.push_back(std::move(t));
    }
}
double GradientBoost::predict(const Vec&x)const{if(trees_.empty()||x.size()!=gains_.size())throw std::invalid_argument("boost not fit or feature count");double s=intercept_;for(auto&t:trees_)s+=rate_*t.predict(x);return s;}
Vec GradientBoost::predict(const Matrix&x)const{Vec p;p.reserve(x.size());for(auto&r:x)p.push_back(predict(r));return p;}
Vec GradientBoost::importance()const{auto g=gains_;double s=std::accumulate(g.begin(),g.end(),0.);if(s>0)for(double&v:g)v/=s;return g;}
void GradientBoost::save(std::ostream&o)const{if(trees_.empty())throw std::logic_error("boost not fit");o<<"BOOST1 "<<gains_.size()<<" "<<trees_.size()<<" "<<std::setprecision(17)<<intercept_<<" "<<rate_<<"\n";serial::vec(o,gains_);for(auto&t:trees_){o<<t.nodes.size()<<"\n";for(auto&n:t.nodes)o<<n.feature<<" "<<n.left<<" "<<n.right<<" "<<std::setprecision(17)<<n.cut<<" "<<n.value<<"\n";}}
GradientBoost GradientBoost::load(std::istream&i){serial::expect(i,"BOOST1");GradientBoost r;int p=serial::count(i,1,128),nt=serial::count(i,1,500);r.intercept_=serial::number(i);r.rate_=serial::number(i);if(r.rate_<=0||r.rate_>1)throw std::invalid_argument("snapshot learning rate");r.gains_=serial::vec(i,p);for(double g:r.gains_)if(g<0)throw std::invalid_argument("snapshot importance");
    for(int t=0;t<nt;++t){int n=serial::count(i,1,1023);Tree tree;tree.nodes.reserve(n);std::vector<int>parents(n,0);
        for(int j=0;j<n;++j){Node x;x.feature=serial::count(i,-1,p-1);x.left=serial::count(i,-1,n-1);x.right=serial::count(i,-1,n-1);x.cut=serial::number(i);x.value=serial::number(i);
            if(x.feature<0){if(x.left!=-1||x.right!=-1)throw std::invalid_argument("malformed leaf");}else{if(x.left<=j||x.right<=j||x.left==x.right)throw std::invalid_argument("cyclic or invalid tree edge");++parents[x.left];++parents[x.right];}tree.nodes.push_back(x);}
        for(int j=1;j<n;++j){if(parents[j]!=1)throw std::invalid_argument("unreachable or shared tree node");}r.trees_.push_back(std::move(tree));}
    return r;}

static double expected_path(int n){if(n<=1)return 0;if(n==2)return 1;return 2*(std::log(double(n-1))+.5772156649015329)-2.*(n-1)/n;}
void IsolationForest::fit(const Matrix&x,int nt,int sample,std::uint32_t seed){check_matrix(x);if(nt<1||nt>500||sample<2)throw std::invalid_argument("forest config");sample_=std::min(sample,int(x.size()));if(sample_<2)throw std::invalid_argument("forest needs two samples");trees_.clear();std::mt19937 rng(seed);int limit=int(std::ceil(std::log2(sample_)));std::vector<int> all(x.size());std::iota(all.begin(),all.end(),0);
    for(int j=0;j<nt;++j){auto idx=all;std::shuffle(idx.begin(),idx.end(),rng);idx.resize(sample_);Tree t;
        std::function<int(const std::vector<int>&,int)> grow=[&](const auto&ids,int depth){int node=int(t.size());t.push_back({-1,-1,-1,0,int(ids.size())});if(depth>=limit||ids.size()<2)return node;
            std::vector<int> fs;Vec lo(x[0].size(),std::numeric_limits<double>::infinity()),hi(x[0].size(),-std::numeric_limits<double>::infinity());
            for(int i:ids)for(std::size_t f=0;f<lo.size();++f){lo[f]=std::min(lo[f],x[i][f]);hi[f]=std::max(hi[f],x[i][f]);}
            for(std::size_t f=0;f<lo.size();++f)if(hi[f]-lo[f]>1e-12)fs.push_back(int(f));
            if(fs.empty())return node;
            int feature=fs[std::uniform_int_distribution<int>(0,int(fs.size())-1)(rng)];double cut=std::uniform_real_distribution<double>(lo[feature],hi[feature])(rng);
            std::vector<int> l,r;for(int i:ids)(x[i][feature]<=cut?l:r).push_back(i);if(l.empty()||r.empty())return node;
            int li=grow(l,depth+1),ri=grow(r,depth+1);t[node]={feature,li,ri,cut,int(ids.size())};return node;};grow(idx,0);trees_.push_back(std::move(t));}}
double IsolationForest::score(const Vec&x)const{if(trees_.empty())throw std::logic_error("forest not fit");double total=0;for(auto&t:trees_){int node=0,depth=0;for(;;){auto&a=t.at(node);if(a.feature<0){total+=depth+expected_path(a.size);break;}node=x.at(a.feature)<=a.split?a.left:a.right;++depth;}}return std::pow(2.,-(total/trees_.size())/expected_path(sample_));}
Vec IsolationForest::score(const Matrix&x)const{Vec p;p.reserve(x.size());for(auto&r:x)p.push_back(score(r));return p;}
static double sigmoid(double x){if(x>=0){double t=std::exp(-x);return 1/(1+t);}double t=std::exp(x);return t/(1+t);}
void Logistic::fit(const Matrix&x,const std::vector<int>&y,int epochs,double lr,double reg){check_matrix(x);if(y.size()!=x.size()||epochs<1||epochs>10000||lr<=0||reg<0)throw std::invalid_argument("logistic config");int pos=0;for(int v:y){if(v!=0&&v!=1)throw std::invalid_argument("labels");pos+=v;}scaler_.fit(x);if(!pos||pos==int(y.size())){w_.assign(x[0].size(),0);b_=std::log((pos+.5)/(y.size()-pos+.5));return;}Matrix z;z.reserve(x.size());for(auto&r:x)z.push_back(scaler_.transform(r));w_.assign(x[0].size(),0);b_=0;double wp=double(y.size())/(2*pos),wn=double(y.size())/(2*(y.size()-pos));
    for(int e=0;e<epochs;++e){Vec g(w_.size());double gb=0;for(std::size_t i=0;i<z.size();++i){double pred=sigmoid(std::inner_product(w_.begin(),w_.end(),z[i].begin(),b_));double err=(pred-y[i])*(y[i]?wp:wn)/y.size();gb+=err;for(std::size_t j=0;j<g.size();++j)g[j]+=err*z[i][j];}for(std::size_t j=0;j<w_.size();++j)w_[j]-=lr*(g[j]+reg*w_[j]);b_-=lr*gb;}}
double Logistic::score(const Vec&x)const{if(w_.empty())throw std::logic_error("logistic not fit");auto z=scaler_.transform(x);return sigmoid(std::inner_product(w_.begin(),w_.end(),z.begin(),b_));}
Vec Logistic::score(const Matrix&x)const{Vec p;p.reserve(x.size());for(auto&r:x)p.push_back(score(r));return p;}
ClassMetrics classification_metrics(const std::vector<int>&y,const Vec&s,double threshold){if(y.size()!=s.size()||y.empty()||!std::isfinite(threshold))throw std::invalid_argument("class metrics");ClassMetrics m;std::vector<std::pair<double,int>> order;order.reserve(y.size());for(std::size_t i=0;i<y.size();++i){if((y[i]!=0&&y[i]!=1)||!std::isfinite(s[i]))throw std::invalid_argument("invalid classification row");bool p=s[i]>=threshold;if(y[i]){if(p)++m.tp;else ++m.fn;}else{if(p)++m.fp;else ++m.tn;}order.push_back({s[i],y[i]});}
    m.precision=double(m.tp)/std::max<std::size_t>(1,m.tp+m.fp);m.recall=double(m.tp)/std::max<std::size_t>(1,m.tp+m.fn);m.f1=2*m.precision*m.recall/std::max(1e-12,m.precision+m.recall);m.accuracy=double(m.tp+m.tn)/y.size();std::sort(order.begin(),order.end());double sum=0;for(std::size_t i=0;i<order.size();){std::size_t j=i+1;while(j<order.size()&&order[j].first==order[i].first)++j;double rank=(i+1+j)/2.;for(std::size_t k=i;k<j;++k)if(order[k].second)sum+=rank;i=j;}
    auto P=m.tp+m.fn,N=m.fp+m.tn;m.auc=P&&N?(sum-double(P)*(P+1)/2)/(double(P)*N):.5;return m;}
double choose_f1_threshold(const std::vector<int>&y,const Vec&s){double best=-1,threshold=1;for(int j=0;j<=100;++j){double t=j/100.;auto m=classification_metrics(y,s,t);if(m.f1>best){best=m.f1;threshold=t;}}return threshold;}
static double dist2(const Vec&a,const Vec&b){double s=0;for(std::size_t i=0;i<a.size();++i){double d=a[i]-b[i];s+=d*d;}return s;}
Clustering kmeans(const Matrix&raw,int k,std::uint32_t seed,int max_iter){check_matrix(raw);if(k<2||k>int(raw.size())||max_iter<1)throw std::invalid_argument("kmeans k");Scaler sc;sc.fit(raw);Matrix x;for(auto&r:raw)x.push_back(sc.transform(r));std::mt19937 rng(seed);
    Clustering o;o.centers.push_back(x[std::uniform_int_distribution<int>(0,int(x.size())-1)(rng)]);while(int(o.centers.size())<k){Vec d;double total=0;for(auto&r:x){double best=std::numeric_limits<double>::infinity();for(auto&c:o.centers)best=std::min(best,dist2(r,c));d.push_back(best);total+=best;}std::size_t idx=0;if(total>0){double v=std::uniform_real_distribution<double>(0,total)(rng);while(idx+1<d.size()&&v>d[idx]){v-=d[idx];++idx;}}else idx=o.centers.size()%x.size();o.centers.push_back(x[idx]);}
    o.labels.assign(x.size(),-1);for(int iter=1;iter<=max_iter;++iter){bool changed=false;Matrix sums(k,Vec(x[0].size()));std::vector<int>counts(k);for(std::size_t i=0;i<x.size();++i){int best=0;double d=dist2(x[i],o.centers[0]);for(int g=1;g<k;++g){double v=dist2(x[i],o.centers[g]);if(v<d){d=v;best=g;}}changed|=o.labels[i]!=best;o.labels[i]=best;++counts[best];for(std::size_t j=0;j<x[i].size();++j)sums[best][j]+=x[i][j];}
        for(int g=0;g<k;++g)if(counts[g])for(std::size_t j=0;j<sums[g].size();++j)o.centers[g][j]=sums[g][j]/counts[g];
        o.iterations=iter;if(!changed)break;}
    for(std::size_t i=0;i<x.size();++i)o.inertia+=dist2(x[i],o.centers[o.labels[i]]);
    double sil=0;for(std::size_t i=0;i<x.size();++i){Vec distances(k,0);std::vector<int>counts(k);for(std::size_t j=0;j<x.size();++j)if(i!=j){distances[o.labels[j]]+=std::sqrt(dist2(x[i],x[j]));counts[o.labels[j]]++;}int own=o.labels[i];if(counts[own]==0)continue;double a=distances[own]/counts[own],b=std::numeric_limits<double>::infinity();for(int g=0;g<k;++g)if(g!=own&&counts[g])b=std::min(b,distances[g]/counts[g]);if(std::isfinite(b)&&std::max(a,b)>0)sil+=(b-a)/std::max(a,b);}o.silhouette=sil/x.size();return o;}
}
