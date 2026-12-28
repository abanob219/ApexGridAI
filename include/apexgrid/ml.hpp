#pragma once
#include "data.hpp"
#include <vector>
#include <string>
#include <cstdint>
#include <iosfwd>
namespace apex {
struct Scaler {
    Vec mean, scale;
    void fit(const Matrix&);
    Vec transform(const Vec&) const;
};
struct RegressionMetrics{double mae{},rmse{},bias{},mape{}; std::size_t n{};};
RegressionMetrics regression_metrics(const Vec& truth,const Vec& pred);
double quantile(Vec values,double q);
double conformal_radius(const Vec& residual,double alpha);
struct Coverage {double fraction{},width{};std::size_t n{};};
Coverage coverage(const Vec&,const Vec&,double radius);
class Ridge {
    Scaler scaler_;Vec weights_;double intercept_{};
public:
    void fit(const Matrix&,const Vec&,double lambda=1.);
    double predict(const Vec&) const;
    Vec predict(const Matrix&) const;
    const Vec& coefficients()const{return weights_;}
    void save(std::ostream&)const;static Ridge load(std::istream&);
};
struct BoostConfig {int trees=65,depth=3,bins=24,min_leaf=35;double learning_rate=.08,subsample=.8;std::uint32_t seed=42;};
class GradientBoost {
    struct Node {int feature=-1,left=-1,right=-1;double cut=0,value=0;};
    struct Tree {std::vector<Node> nodes;double predict(const Vec&)const;};
    std::vector<Tree> trees_;Vec gains_;double intercept_{},rate_{};
public:
    void fit(const Matrix&,const Vec&,const BoostConfig& cfg={});
    double predict(const Vec&) const;
    Vec predict(const Matrix&) const;
    Vec importance() const;
    std::size_t size()const{return trees_.size();}
    void save(std::ostream&)const;static GradientBoost load(std::istream&);
};
struct NeuralConfig {int hidden1=24,hidden2=12,epochs=30,batch=256,patience=6;double learning_rate=.002,l2=.0001;std::uint32_t seed=42;};
struct EpochMetrics {int epoch{};double train_mse{},validation_mae{};};
class NeuralRegressor {
    Scaler scaler_;Vec w_;int inputs_{},h1_{},h2_{};double target_mean_{},target_scale_{1};std::vector<EpochMetrics> history_;int best_epoch_{};
public:
    void fit(const Matrix&,const Vec&,const Matrix&,const Vec&,const NeuralConfig& cfg={});
    double predict(const Vec&) const;
    Vec predict(const Matrix&)const;
    const std::vector<EpochMetrics>& history()const{return history_;}
    int best_epoch()const{return best_epoch_;}
    std::size_t parameters()const{return w_.size();}
    void save(std::ostream&)const;static NeuralRegressor load(std::istream&);
};
double neural_gradient_check();
class IsolationForest {
    struct Node{int feature=-1,left=-1,right=-1;double split{};int size{};};
    using Tree=std::vector<Node>;
    std::vector<Tree> trees_;int sample_=0;
public:
    void fit(const Matrix&,int trees=80,int sample=256,std::uint32_t seed=42);
    double score(const Vec&)const;
    Vec score(const Matrix&)const;
};
class Logistic {
    Scaler scaler_;Vec w_;double b_{};
public:
    void fit(const Matrix&,const std::vector<int>&,int epochs=300,double lr=.075,double l2=.001);
    double score(const Vec&)const;
    Vec score(const Matrix&)const;
};
struct ClassMetrics {std::size_t tp{},fp{},tn{},fn{};double precision{},recall{},f1{},accuracy{},auc{};};
ClassMetrics classification_metrics(const std::vector<int>&,const Vec&,double threshold);
double choose_f1_threshold(const std::vector<int>&,const Vec&);
struct Clustering {std::vector<int> labels;Matrix centers;double inertia{},silhouette{};int iterations{};};
Clustering kmeans(const Matrix&,int k,std::uint32_t seed=42,int max_iter=100);
}
