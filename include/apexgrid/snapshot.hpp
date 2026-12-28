#pragma once
#include "ml.hpp"
#include <istream>
#include <ostream>
#include <optional>

namespace apex {
void write_snapshot(std::ostream&, const std::string& payload);
std::string read_snapshot(std::istream&);

// A checked snapshot is parsed once and then reused across predictions.
class SnapshotModel {
    std::string name_;
    std::optional<Ridge> ridge_;
    std::optional<GradientBoost> boost_;
    std::optional<NeuralRegressor> neural_;
public:
    static SnapshotModel load(std::istream&);
    const std::string& name() const { return name_; }
    double predict(const Vec&) const;
    Vec predict(const Matrix&) const;
};
double snapshot_forecast(std::istream&, const Vec&, std::string* model_name=nullptr);
}
