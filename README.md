# ApexGridAI
### Native C++ energy intelligence and optimization laboratory

ApexGridAI is an AI-assisted research portfolio prototype for energy demand prediction, anomaly diagnosis and constrained energy scheduling. The C++20 engine trains and evaluates models from scratch, using only the standard library. A Python API and local MCP adapter expose bounded, advisory-only requests; a browser dashboard makes the measured experiments inspectable.

**No paid API or proprietary dataset is required.** There is no connection to a building management system, no trading, and no facility dispatch.

## Results

Two distinct experiments were actually executed. The first is a deterministic commercial-building simulator; the second uses historical industrial energy readings from an openly licensed UCI dataset. They are not interchangeable.

### 1. Simulated commercial-building portfolio

12 buildings × 365 days, with a seven-day lag warm-up; **103,104 hourly observations**. Chronological split: 66,816 fitting, 15,552 validation/calibration, 20,736 holdout rows (19,853 normal and 883 injected fault rows). Selection uses the first normal validation half; interval calibration uses only the later half.

| Model | Normal validation MAE (kW) | Normal holdout MAE (kW) | All holdout MAE (kW) |
|---|---:|---:|---:|
| Seasonal baseline | 11.60 | 12.10 | 14.27 |
| Ridge | 7.74 | 8.17 | 10.62 |
| Histogram gradient boosting | 8.38 | 9.09 | 11.43 |
| Ridge + residual boosting | 6.59 | 7.48 | 9.94 |
| Neural MLP (selected) | 3.84 | **4.00** | 6.44 |

The selected MLP reduced normal holdout MAE by 66.9% against the seasonal baseline in this simulator. Across three independent 103,104-row seeds, its normal holdout MAE was 3.73–4.41 kW. Normal split-conformal empirical coverage was 90.37%, 91.80%, and 91.13%; nominal 90%. These are **synthetic results**, not claimed performance at real buildings.

### 2. Real historical industrial benchmark

**35,040 readings** from [UCI Steel Industry Energy Consumption](https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption), CC BY 4.0, 2018 data. Forecast energy in the target 15-minute interval (kWh), using strictly historical usage and calendar features. The horizon-specific purge prevents fitting, selecting or calibrating with targets unavailable at a following forecast's issue time. Six approaches train, compare and evaluate at each horizon; gradient boosting was selected on the validation partition in all three experiments.

| Ahead | Persistence MAE | 24h seasonal MAE | Selected MAE | Empirical interval coverage |
|---|---:|---:|---:|---:|
| 15 min | 5.47 | 14.98 | **5.30** | 90.81% |
| 60 min | 12.42 | 14.98 | **8.96** | 91.29% |
| 240 min | 23.26 | 14.98 | **12.19** | 91.64% |

For the 60-minute forecast, there are 22,336 fitting, 2,402 model-selection, 2,747 interval-calibration and 6,874 final holdout targets, with 9 targets purged at partition boundaries. MAE is 27.82% below persistence after this stricter chronology check. The dataset is one industrial site; it is **not** a commercial-building validation study. See [data provenance](docs/DATA_LICENSE.md), [model card](docs/MODEL_CARD.md) and measured output in `artifacts/`.

## Scalability and inference measurements

The maximum supported C++ CLI configuration (40 buildings over 730 days, 65 boosting trees) was actually trained on **694,080** synthetic hourly observations. It had 139,200 holdout rows and selected the neural MLP (normal holdout MAE 3.59 kW vs 12.01 seasonal). End-to-end measured wall time was 63.25 s; peak child process RSS was approximately 422 MiB.

A separate native batch inference command loads the saved snapshot only once, accepts a local feature CSV without headers (16 values per row), and returns JSON predictions. On three 100,000-row synthetic runs, measured median wall time was 0.246 s (approximately 406,000 predictions/s, including CSV parsing and JSON output). These numbers are hardware- and run-specific, not a service-level promise. The inputs deliberately vary temperature around a fixed synthetic example; this is a throughput test, not a generalization study.

Reproduce with `python tools/scale.py` and `python tools/inference_bench.py`. Raw large reports and CSV inputs are temporary; measured summary artifacts are checked in.

## Implemented algorithms

- Standardized ridge regression via pivoted normal equations.
- Quantile-binned gradient boosted regression trees with depth, leaf-size and subsampling limits.
- Hybrid residual fitting and a two-hidden-layer MLP: ReLU, Adam, regularization, gradient clipping and validation early stopping. Numerical gradient verification.
- Split-conformal empirical forecast intervals, model selection, per-building holdout evaluation and population stability index.
- Isolation forest, absolute residual thresholds and weighted logistic fault classification. Thresholds are tuned on data separate from classifier fitting.
- Training-only standardized k-means++ and silhouette.
- Successive shortest augmenting path min-cost max-flow with reduced-cost Dijkstra; explicit flexible-load shortfalls. Independent feasibility and cost checks.
- Finite-state dynamic programming for discrete battery dispatch with charge/discharge efficiencies, terminal SOC, optional hard cap and peak penalty. An independent JavaScript implementation runs on the hosted explorer.
- Versioned, bounded, checksummed C++ model snapshots. A local CLI prediction reloads model weights instead of retraining; batch inference reuses a single parsed snapshot.

## Quick start (Linux/macOS, no paid services)

Prerequisites: C++20 compiler (GCC or Clang), make, Python 3.10+, and Node.js 20+ for dashboard tests. Optional Chromium/Playwright for full browser smoke.

```bash
make -j2 all
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-mcp.txt
make test
make demo
python -m apexgrid
```

Open **http://127.0.0.1:8780**. All five dashboard views use measured output by default. Locally, new inference, asynchronous training and native what-if are enabled. The hosted site is a static benchmark explorer and browser-only battery sandbox; it cannot execute native C++ or expose a live native MCP server.

### Native CLI
```bash
./build/apexgrid train --seed 42 --buildings 12 --days 365 --trees 65 \
  --output artifacts/report.json --model-output artifacts/model_snapshot.apx
./build/apexgrid simulate --seed 17 --days 120 --day 119 --scenario carbon --carbon-weight 0.5
./build/apexgrid simulate --scenario tight --grid-cap 1
# Optional, explicitly fetch and hash-check the public dataset:
python tools/download_uci.py
./build/apexgrid benchmark-real --input local-data/Steel_industry_data.csv \
  --horizon-steps 4 --output artifacts/real_benchmark.json
python tools/stress.py
python tools/build_demo.py
```

Train and stress outputs differ in measured runtime across machines. The stored artifacts were generated by the native engine. Rebuilding with a different standard library can cause small deterministic random-sequence/float differences; tests check numerical/model invariants rather than brittle wall-clock timing.

### API and MCP

Visit `/docs` on the local API for its OpenAPI schema. Example simulation:

```bash
curl -s http://127.0.0.1:8780/api/whatif -H 'Content-Type: application/json' \
   -d '{"seed":42,"scenario":"carbon","carbon_weight":0.25}'
```

MCP stdio command: `python -m mcp_bridge.server` from the repository root, with this project's virtual environment selected. Five read-only tools expose benchmark comparison, per-building forecast replay, real-data metrics, bounded synthetic scenario and saved-model example prediction. This is an actual MCP server protocol implementation, not a ChatGPT integration already installed in any user's account. See [operations guide](docs/OPERATIONS.md).

## Verification

- C++ tests: 12,982 invariant checks; sanitizer-checked core with leak detection disabled, finite-difference gradient verification, snapshot corruption/round trips, strict time-series ordering and origin checks, 30 exhaustive flow oracles and 25 exhaustive battery oracles.
- Python integration (11 tests): batch inference parity, API schema/validation, actual native CLI, corrupted model rejection, training job lifecycle, report invariants, actual MCP stdio list and calls.
- JavaScript: five dashboard views, 12 selectable buildings, four scenarios, three real horizons, independent battery DP objective parity and infeasibility.
- An optional real browser test (`python tests/browser_smoke.py`) requires local Playwright Chromium. Browser testing was not completed in the development container because the Chromium binary was missing; renderer and loopback HTTP tests did pass.

## Repository

```text
include/apexgrid/       Native public headers, typed contracts
src/                    C++ ML, data, optimization, persistence & CLI
apexgrid/               FastAPI loopback service
mcp_bridge/             Read-only MCP stdio tools
web/                    Interactive static dashboard, actual run outputs
tools/                  Data download, benchmarks, export, validation
artifacts/              Measured reports and synthetic model snapshot
tests/                  Native, integration and dashboard tests
docs/                   Architecture, model card, operation, provenance
.github/workflows/      Reproducible CI
```

**Scope:** research prototype and learning portfolio. Optimization operates on assumed load/tariff/carbon and bounded discrete tasks; it is not a certified building controller, engineering design, or proof of financial savings. 
