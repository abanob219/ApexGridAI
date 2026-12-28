# Explore and explain ApexGridAI

This is an AI-assisted portfolio research project. Before using it as evidence in an interview, run it yourself and understand the architecture, tests and limitations. Do not claim an internship, production deployment, independent authorship, or actual savings at a customer building.

## 10-minute walkthrough

1. Run `make -j2 all`, then `./build/apexgrid --help`.
2. Run `make test`; notice the exhaustive scheduling oracles, finite-difference gradient check, real-date chronology, and corrupted snapshot rejection.
3. Run the training example: `./build/apexgrid train --seed 17 --buildings 3 --days 100 --trees 15 --output /tmp/apex-experiment.json --model-output /tmp/apex-model.apx`. Compare the validation and holdout metrics with the default benchmark; explain why scale changes results.
4. Open the dashboard locally with `python -m apexgrid`; choose a building, inspect forecast error and injected faults. In the industrial view choose a 15-, 60-, and 240-minute horizon. In Optimization choose “tight”; do not interpret the lower cost of partial service as savings.
5. Run a new scenario in the local dashboard or CLI. Change seed, carbon weight or hard cap. Look at the served/shortfall fields and battery SOC.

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
