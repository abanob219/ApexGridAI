#include "apexgrid/snapshot.hpp"
#include "apexgrid/ml.hpp"
#include "apexgrid/serialization.hpp"
#include <cstdint>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
namespace apex {
namespace {
std::uint64_t fnv(const std::string&s){std::uint64_t h=14695981039346656037ull;for(unsigned char c:s){h^=c;h*=1099511628211ull;}return h;}
}
void write_snapshot(std::ostream&o,const std::string&p){if(p.empty()||p.size()>5'000'000)throw std::invalid_argument("snapshot payload size");o<<"APEXGRID-SNAPSHOT-1 "<<p.size()<<" "<<std::hex<<fnv(p)<<std::dec<<"\n";o.write(p.data(),std::streamsize(p.size()));if(!o)throw std::runtime_error("snapshot write failed");}
std::string read_snapshot(std::istream&i){std::string tag;std::size_t n;std::uint64_t checksum;if(!(i>>tag>>n>>std::hex>>checksum>>std::dec)||tag!="APEXGRID-SNAPSHOT-1"||n<1||n>5'000'000||i.get()!='\n')throw std::invalid_argument("snapshot header");std::string p(n,'\0');if(!i.read(p.data(),std::streamsize(n))||i.peek()!=std::char_traits<char>::eof()||fnv(p)!=checksum)throw std::invalid_argument("snapshot length/checksum mismatch");return p;}
SnapshotModel SnapshotModel::load(std::istream& input) {
    SnapshotModel model;
    std::istringstream payload(read_snapshot(input));
    serial::expect(payload, "APEXGRID-FIT-1");
    if (!(payload >> model.name_)) throw std::invalid_argument("model name");
    if (model.name_ == "ridge") model.ridge_ = Ridge::load(payload);
    else if (model.name_ == "gradient_boost") model.boost_ = GradientBoost::load(payload);
    else if (model.name_ == "ridge_residual_boost") {
        model.ridge_ = Ridge::load(payload);
        model.boost_ = GradientBoost::load(payload);
    } else if (model.name_ == "neural_mlp") model.neural_ = NeuralRegressor::load(payload);
    else if (model.name_ != "seasonal") throw std::invalid_argument("unknown snapshot model");
    payload >> std::ws;
    if (!payload.eof()) throw std::invalid_argument("snapshot trailing data");
    return model;
}
double SnapshotModel::predict(const Vec& x) const {
    if (x.size() != 16) throw std::invalid_argument("expected 16 synthetic-building features");
    for (double v : x) {
        if (!std::isfinite(v) || std::abs(v) > 1e7) throw std::invalid_argument("prediction feature bound");
    }
    double y = 0;
    if (name_ == "seasonal") y = .65*x[11] + .35*x[12];
    else if (name_ == "ridge") y = ridge_->predict(x);
    else if (name_ == "gradient_boost") y = boost_->predict(x);
    else if (name_ == "ridge_residual_boost") y = ridge_->predict(x) + boost_->predict(x);
    else if (name_ == "neural_mlp") y = neural_->predict(x);
    else throw std::logic_error("uninitialized snapshot model");
    if (!std::isfinite(y)) throw std::invalid_argument("nonfinite model output");
    return std::max(0., y);
}
Vec SnapshotModel::predict(const Matrix& x) const {
    Vec result;
    result.reserve(x.size());
    for (const auto& row : x) result.push_back(predict(row));
    return result;
}
double snapshot_forecast(std::istream& input, const Vec& x, std::string* name) {
    auto model = SnapshotModel::load(input);
    if (name) *name = model.name();
    return model.predict(x);
}
}
