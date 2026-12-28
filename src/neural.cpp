#include "apexgrid/ml.hpp"
#include "apexgrid/serialization.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
namespace apex {
namespace {
struct Layout {
    int in,h1,h2,a1,b1,a2,b2,a3,b3,n;
    Layout(int i,int j,int k):in(i),h1(j),h2(k),a1(0),b1(i*j),a2(b1+j),b2(a2+j*k),a3(b2+k),b3(a3+k),n(b3+1){}
};
double forward(const Layout&l,const Vec&w,const Vec&x,Vec&h,Vec&g){
    for(int i=0;i<l.h1;++i){double z=w[l.b1+i];for(int j=0;j<l.in;++j)z+=w[l.a1+i*l.in+j]*x[j];h[i]=std::max(0.,z);}
    for(int i=0;i<l.h2;++i){double z=w[l.b2+i];for(int j=0;j<l.h1;++j)z+=w[l.a2+i*l.h1+j]*h[j];g[i]=std::max(0.,z);}
    double z=w[l.b3];for(int j=0;j<l.h2;++j)z+=w[l.a3+j]*g[j];return z;
}
double grad(const Layout&l,const Vec&w,const Vec&x,double y,Vec&h,Vec&g,Vec&d,Vec&out){
    double pred=forward(l,w,x,h,g),delta=pred-y;
    out[l.b3]+=delta;
    for(int j=0;j<l.h2;++j){out[l.a3+j]+=delta*g[j];d[j]=g[j]>0?delta*w[l.a3+j]:0;out[l.b2+j]+=d[j];for(int i=0;i<l.h1;++i)out[l.a2+j*l.h1+i]+=d[j]*h[i];}
    for(int i=0;i<l.h1;++i){double dt=0;for(int j=0;j<l.h2;++j)dt+=d[j]*w[l.a2+j*l.h1+i];if(h[i]<=0)dt=0;out[l.b1+i]+=dt;for(int j=0;j<l.in;++j)out[l.a1+i*l.in+j]+=dt*x[j];}
    return .5*delta*delta;
}
}
void NeuralRegressor::fit(const Matrix&x,const Vec&y,const Matrix&v,const Vec&vy,const NeuralConfig&c){
    if(x.empty()||v.empty()||x.size()!=y.size()||v.size()!=vy.size()||c.hidden1<2||c.hidden1>128||c.hidden2<2||c.hidden2>128||c.epochs<1||c.epochs>150||c.batch<1||c.learning_rate<=0||c.patience<1)throw std::invalid_argument("neural config");
    scaler_.fit(x);inputs_=int(x[0].size());h1_=c.hidden1;h2_=c.hidden2;Layout l(inputs_,h1_,h2_);
    target_mean_=std::accumulate(y.begin(),y.end(),0.)/y.size();double sq=0;for(double a:y){if(!std::isfinite(a))throw std::invalid_argument("invalid target");sq+=(a-target_mean_)*(a-target_mean_)/y.size();}target_scale_=std::max(1e-8,std::sqrt(sq));
    Matrix xx,vv;xx.reserve(x.size());vv.reserve(v.size());for(auto&r:x)xx.push_back(scaler_.transform(r));for(auto&r:v)vv.push_back(scaler_.transform(r));
    std::mt19937 rng(c.seed);std::normal_distribution<double>g0(0,std::sqrt(2./inputs_)),g1(0,std::sqrt(2./h1_)),g2(0,std::sqrt(1./h2_));
    w_.assign(l.n,0);for(int k=l.a1;k<l.b1;++k)w_[k]=g0(rng);for(int k=l.a2;k<l.b2;++k)w_[k]=g1(rng);for(int k=l.a3;k<l.b3;++k)w_[k]=g2(rng);
    Vec m(l.n),s(l.n),g(l.n),h(h1_),u(h2_),d(h2_),best=w_;std::vector<std::size_t>ids(x.size());std::iota(ids.begin(),ids.end(),0);
    double best_mae=std::numeric_limits<double>::infinity(),b1pow=1,b2pow=1;int bad=0;history_.clear();best_epoch_=0;
    for(int epoch=1;epoch<=c.epochs;++epoch){std::shuffle(ids.begin(),ids.end(),rng);double train=0;
        for(std::size_t off=0;off<ids.size();off+=c.batch){std::fill(g.begin(),g.end(),0);std::size_t end=std::min(ids.size(),off+c.batch);
            for(std::size_t k=off;k<end;++k){auto i=ids[k];train+=2*grad(l,w_,xx[i],(y[i]-target_mean_)/target_scale_,h,u,d,g);}
            double norm=0;for(int j=0;j<l.n;++j){g[j]/=end-off;g[j]+=c.l2*w_[j];norm+=g[j]*g[j];}double factor=norm>25?5/std::sqrt(norm):1;b1pow*=.9;b2pow*=.999;
            for(int j=0;j<l.n;++j){double z=g[j]*factor;m[j]=.9*m[j]+.1*z;s[j]=.999*s[j]+.001*z*z;w_[j]-=c.learning_rate*(m[j]/(1-b1pow))/(std::sqrt(s[j]/(1-b2pow))+1e-8);}
        }
        double mae=0;for(std::size_t i=0;i<vv.size();++i){double pred=target_mean_+target_scale_*forward(l,w_,vv[i],h,u);mae+=std::abs(pred-vy[i])/vv.size();}
        history_.push_back({epoch,train/ids.size(),mae});if(mae<best_mae-1e-7){best_mae=mae;best=w_;best_epoch_=epoch;bad=0;}else if(++bad>=c.patience)break;
    }
    w_=std::move(best);
}
double NeuralRegressor::predict(const Vec&x)const{if(w_.empty())throw std::logic_error("neural model not fitted");Layout l(inputs_,h1_,h2_);Vec h(h1_),u(h2_);return target_mean_+target_scale_*forward(l,w_,scaler_.transform(x),h,u);}
Vec NeuralRegressor::predict(const Matrix&x)const{Vec y;y.reserve(x.size());for(auto&r:x)y.push_back(predict(r));return y;}
void NeuralRegressor::save(std::ostream&o)const{if(w_.empty())throw std::logic_error("neural not fit");o<<"NEURAL1 "<<inputs_<<" "<<h1_<<" "<<h2_<<" "<<best_epoch_<<" "<<std::setprecision(17)<<target_mean_<<" "<<target_scale_<<"\n";serial::vec(o,scaler_.mean);serial::vec(o,scaler_.scale);serial::vec(o,w_);}
NeuralRegressor NeuralRegressor::load(std::istream&i){serial::expect(i,"NEURAL1");NeuralRegressor r;r.inputs_=serial::count(i,1,128);r.h1_=serial::count(i,2,128);r.h2_=serial::count(i,2,128);r.best_epoch_=serial::count(i,1,150);r.target_mean_=serial::number(i);r.target_scale_=serial::number(i);if(r.target_scale_<=0)throw std::invalid_argument("snapshot target scale");r.scaler_.mean=serial::vec(i,r.inputs_);r.scaler_.scale=serial::vec(i,r.inputs_);serial::scale_valid(r.scaler_.scale);Layout l(r.inputs_,r.h1_,r.h2_);r.w_=serial::vec(i,l.n);return r;}

double neural_gradient_check(){
    Layout l(3,3,2);Vec w(l.n),x={.4,.7,-.2};for(int i=0;i<l.n;++i)w[i]=.13+std::sin(i*.7)*.05;Vec h(l.h1),u(l.h2),d(l.h2),analytic(l.n);double y=.35;
    grad(l,w,x,y,h,u,d,analytic);double err=0;const double eps=1e-5;
    auto loss=[&](){double e=forward(l,w,x,h,u)-y;return .5*e*e;};
    for(int i=0;i<l.n;++i){double prev=w[i];w[i]=prev+eps;double a=loss();w[i]=prev-eps;double b=loss();w[i]=prev;err=std::max(err,std::abs(analytic[i]-(a-b)/(2*eps)));}
    return err;
}
}
