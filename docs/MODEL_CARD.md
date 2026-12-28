# Model card and evaluation boundaries

## Intended purpose
Explore native ML engineering, reproducible evaluation, anomaly diagnosis and constrained scheduling. This prototype has no live facility telemetry, authenticated operator interface, certified controller, energy-market forecast, or guarantee of savings.

## Simulated portfolio
- Seeded generation of weather, load, schedules, tariffs, carbon and injected faults across 12 synthetic commercial buildings for 365 days. Warm-up removes seven days. Simulation has designed seasonal/occupancy structure; synthetic labels are known by construction.
- Conditional hour-level forecast uses synthetic known scenario weather and planned occupancy, calendar, static building properties and demand lags (24 h, 168 h, previous 24-hour mean). Normal training rows precede injection. Normal-only validation selection, normal-only disjoint residual calibration, holdout never selects model.
- Report both normal-row and all-row holdout. Normal interval coverage 90.37%; all-row coverage 86.53%. These differ because injected faults deliberately perturb demand. Normal label availability is a simulation assumption.
- Fault evaluation (883 labeled injected faults on final holdout): residual method F1 0.919; unsupervised isolation forest 0.882; trained weighted logistic 0.982. The latter uses simulator labels, not confirmed operational fault labels. Across independent seeds, isolation forest F1 varied substantially (roughly 0.65–0.88); this is a useful limitation, not hidden.
- K-means uses training load shape profiles; silhouette 0.315 in seed 42, indicating limited separation. No assertion of physical building types.

## Real industrial experiment
Source and license: [UCI Steel Industry Energy Consumption](https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption), DOI 10.24432/C52G8C. Official raw file is not bundled; verified downloader retrieves it if requested.

The engine sorts source timestamps, enforces 15-minute cadence and rejects duplicate or missing intervals. Only past measured energy and calendar are predictors. For origin t and horizon h, predicted target is interval energy at t+h; use no usage after t. At each target split boundary, purge h−1 rows from the earlier split so the latest earlier target is no later than the next split's first forecast origin. Selection, calibration and final holdout remain separate. This is a rolling historical hindcast, not a live forecasting deployment. Ordinary conformal assumptions do not strictly hold for dependent time series. No extrapolation claim to another factory or commercial buildings.

At 15 minutes, persistence is already strong and gradient boosting offers only modest improvement. At 60 and 240 minutes, gradient boosting outperforms the provided baselines on this test partition. Six model comparisons, including weaker approaches, remain in the report. The historical benchmark cannot establish economic savings or generalized fault-detection accuracy.

## Optimization
Scenario horizons are 24 hours; tariffs, carbon, occupancy and loads are synthetic assumptions. Cost and carbon scenarios serve all 417 kWh requested. Peak stress serves 348/417 and tight capacity stress 48/417. The latter two are infeasible for complete service; do not calculate a savings percentage for them. Hard battery grid caps may be independently infeasible and no trajectory is fabricated.

## Future work
Collect independently licensed multi-building datasets; rolling-origin evaluation across seasons; weather forecast uncertainty; external holdout sites; controlled missing-data policies; calibrated fault labels; global co-optimization and properly validated operational constraints. Retraining should be versioned and reviewed before any deployment.
