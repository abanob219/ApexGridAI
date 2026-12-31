# Explore and explain ApexGridAI

This is an AI-assisted portfolio research project. Before using it as evidence in an interview, run it yourself and understand the architecture, tests and limitations. Do not claim an internship, production deployment, independent authorship, or actual savings at a customer building.

## Start with the standalone interactive demo (no setup)

Download [`docs/index.html`](index.html) and open it in any modern browser, or use the published GitHub Pages version if enabled. The single file includes its own styling, sample data and JavaScript, requires no Internet connection, and executes a new optimization whenever you click **Solve scenario**.

- **Default:** the 24-hour synthetic load and tariffs are embedded from the recorded C++ cost scenario. Browser optimum cost is $8,487.83; the native recorded objective is $8,487.825887. The difference before rounding is about $0.00000022. At zero carbon weight, cost-equivalent dispatches may have different emissions or peak metrics.
- **Change the problem:** increase demand by 25%, adjust peak electricity prices, or change the carbon value. The app recomputes a finite-state dynamic program rather than replaying an animation.
- **Test the constraints:** set battery capacity to zero for a no-battery reference; set the hard grid cap to 2,345 kW at default demand and capacity to see a feasible optimized dispatch but an infeasible no-battery reference. Cost comparison is intentionally withheld for non-comparable scenarios. A 1 kW cap rejects the problem.
- **Explain the assumptions:** a discrete battery with equal charge/discharge efficiencies, a fixed terminal state of charge, assumed prices/carbon and no exports, demand charges or degradation costs. The result is an illustrative objective, not actual savings.

The demo implements a JavaScript variant of the native battery algorithm; it cannot run the C++ forecasting model, min-cost flow, native API or MCP server. For an interview, use the quick demo first and the native workflow below for the full application.

### Reproduce the validation

```bash
node tests/test_public_demo.js
make test
```

The standalone JS check runs the actual delivered page script with a minimal DOM adapter; it tests the 24-hour output, default native objective parity, a miniature exhaustive oracle, changed sliders, zero battery, SOC/rate invariants and feasible/infeasible caps. It is not a visual-layout test. An optional real Chromium check is available as `python tests/public_demo_smoke.py` after installing Playwright and Chromium. The JavaScript checks passed locally; the Chromium browser binary was unavailable in the development execution environment and layout smoke remains unverified by that test.

## 10-minute walkthrough

1. Run `make -j2 all`, then `./build/apexgrid --help`.
2. Run `make test`; notice the exhaustive scheduling oracles, finite-difference gradient check, real-date chronology, and corrupted snapshot rejection.
3. Run the training example: `./build/apexgrid train --seed 17 --buildings 3 --days 100 --trees 15 --output /tmp/apex-experiment.json --model-output /tmp/apex-model.apx`. Compare the validation and holdout metrics with the default benchmark; explain why scale changes results.
4. Open the dashboard locally with `python -m apexgrid`; choose a building, inspect forecast error and injected faults. In the industrial view choose a 15-, 60-, and 240-minute horizon. In Optimization choose “tight”; do not interpret the lower cost of partial service as savings.
5. Run a new scenario in the local dashboard or CLI. Change seed, carbon weight or hard cap. Look at the served/shortfall fields and battery SOC.

### Verified benchmark evidence

| Experiment | Baseline | Selected / result | Scope |
| --- | ---: | ---: | --- |
| Default 12-building, 103,104-row run | 12.10 kW MAE | 4.00 kW MLP MAE | Synthetic normal holdout |
| Fresh mini-run: seed 17, 3 buildings, 100 days, 15 trees | 12.95 kW MAE | 6.57 kW ridge + residual boosting MAE | 6,696 synthetic rows; model selection changes with dataset scale |
| Historical industrial 60-minute forecast | 12.42 kWh MAE | 8.96 kWh gradient boosting MAE | One UCI steel plant; 35,040 readings, chronology-preserving holdout |

The mini-run above was freshly executed with the exact step 3 command. It selected ridge + residual boosting (not the default MLP). Its empirical normal-holdout interval coverage was 85.42%, below the nominal 90%; discuss why calibration on limited simulated samples should not be assumed reliable under distribution shifts. The stored default experiment's normal-holdout coverage was 90.37%.

Run the core binary `./build/test_core` after compiling with `make build/test_core`. A fresh run passed **12,982 native invariant checks**, including exhaustive battery and flow oracles. This is unit/invariant evidence, not evidence of customer adoption, validated cost savings, or a production service.

## Questions to practice

- **Why C++?** All learning, forecast features, classification, model snapshot reuse and graph/DP optimization are native C++20. It gives direct ownership of memory, data structures and algorithm complexity. Python is only the application/MCP boundary.
- **How is leakage controlled?** In industrial forecasting, features use usage no later than origin. Train, selection, interval calibration and holdout are ordered, with h−1 targets purged at boundaries; therefore each decision is available at the first subsequent issue time.
- **Why compare naïve baselines?** A complicated model that doesn't beat persistence is not necessarily useful. At 15 minutes, persistence is strong. Show the measured comparisons, including weaker models.
- **How does min-cost flow work?** Tasks and hours are graph nodes, feasible windows create edges, capacities constrain demand/hour, cost reflects tariff and carbon. Negative reverse edges allow reassignment; potentials ensure Dijkstra sees nonnegative reduced costs. The method maximizes served demand before choosing minimum rounded cost.
- **Why battery DP?** The decision is constrained by adjacent state of charge, so current minimum-cost prefix by SOC is sufficient. Dynamic programming tracks transitions through the day and enforces identical start/end SOC. The system does not jointly optimize flow and battery.
- **What are the strongest limitations?** Synthetic building signal and fault design; one historical industrial dataset; time-series dependence affects uncertainty; no deployed real facility controller; no engineering or financial savings validation.

## Make a personal contribution

Choose one issue, write a small change and commit it yourself:
- Add another seasonal baseline using prior-week usage, compare chronologically.
- Add a battery degradation penalty and one exhaustive oracle case.
- Add a feature missingness policy and explain exactly how it affects evaluation.
- Extend model report with error by hour of day and write invariant tests.

The strongest portfolio story is being able to explain and extend the system confidently.
