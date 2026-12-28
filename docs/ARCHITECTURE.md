# System architecture

## Boundaries

```mermaid
flowchart LR
  A[Synthetic telemetry] --> B[Chronological features]
  C[Optional official UCI CSV] --> D[Sorted historical windows]
  B --> E[C++ training and selection]
  D --> E
  E --> F[Disjoint conformal calibration]
  F --> G[Final holdout report]
  E --> H[Checked model snapshot]
  G --> I[Measured dashboard artifacts]
  B --> J[Scenario forecast]
  J --> K[Flexible-load min-cost max-flow]
  K --> L[Battery finite-state DP]
  L --> M[Independent verifiers]
  H --> N[Loopback Python API]
  M --> N
  I --> O[Static dashboard]
  N --> O
  N --> P[MCP read-only adapter]
```

The project does not require Python for learning or optimization. The native binary performs model fitting, feature generation, inference, classification and scheduling. Python marshals controlled command line arguments; the static dashboard renders measured output and independently solves a discrete battery problem. UI hosted mode is clearly distinct from local native mode.

## Numerical models

Let training matrix X have n rows and d features. Ridge standardizes columns using training-only mean and scale, solves regularized normal equations with pivoted elimination, and predicts from retained coefficients. Complexity roughly O(nd²+d³). Normal equations may amplify conditioning issues; stronger numerical factorization is a future extension. Boosting computes training quantile cut points, builds bounded-depth regression trees using histogram split-gain evaluation, and fits residuals under shrinkage and deterministic seeded row subsampling. Hybrid boosting fits residuals of the ridge predictor. The MLP uses two ReLU layers (24 and 12 units), a scalar regression target, mini-batch Adam, L2 regularization, gradient clipping and validation early stopping.

Calibrated radius uses the finite-sample residual quantile; its test coverage is empirical under temporal dependence. Feature drift reports PSI using train-derived bins, and may flag seasonal shifts rather than errors.

After telemetry is observed, residual diagnostics can use observed demand; forecast features cannot use future demand. Residual thresholds and isolation forest quantile thresholds are measured on later validation data. Weighted logistic regression fits simulated fault labels on a separate interval, then selects threshold by validation F1.

## Optimization contracts

Each flexible task has requested integer kWh, release hour, deadline and per-hour limit. Source-to-task and hour-to-sink capacities constrain task volume and shared hourly capacity; task-to-hour edges carry rounded objective cost (tariff + carbon weight × intensity). A shortest-augmenting-path solver maximizes feasible volume then minimizes the fixed-point costs. Reduced-cost Dijkstra uses potentials; reverse edges allow previous assignments to be revised. Worst-case time depends on flow augmentation count and graph size. A separate verifier reconstructs each allocation, capacities and objective. Infeasibility is explicit: no fake savings from dropped load.

Battery state s[h] is integer energy in kWh, with bounded charge/discharge transition. Grid load is predicted load plus charge/efficiency or minus delivered discharge. The recursion minimizes accumulated tariff, carbon and optional squared excess above the peak target over admissible next states. With H hours, C capacity states, R transition radius, complexity O(H C R), memory O(H C). Backtracking returns SOC, grid load and charge/discharge; final state equals initial state. Hard-cap failure returns no trajectory. The two-stage flow followed by battery DP is **not** a globally coupled optimization; it solves two bounded subproblems.

## Persistence

The APEXGRID-SNAPSHOT-1 envelope specifies payload length and FNV-1a checksum. APEXGRID-FIT-1 payload tags the selected model and stores validated dimensions, means, scales and weights/tree nodes with round-trip precision. Bounds prevent large input payloads, malformed dimensions and invalid tree topology. This checksum detects accidental corruption, **not authenticity**. Do not load untrusted model snapshots into a privileged process. The API uses a fixed bundled snapshot, not arbitrary paths.

Batch prediction loads a checked SnapshotModel once and keeps the parsed model in memory across up to 200,000 local input rows. The local API intentionally invokes one bounded subprocess for individual inference; the separate batch benchmark measures the native pipeline instead of measuring the Python HTTP layer.
