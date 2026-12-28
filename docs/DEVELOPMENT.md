# Experiment development status

The native C++20 engine, Python loopback API, static dashboard and read-only MCP stdio adapter are implemented. Native model snapshots store a checked, bounded format; the training report includes exact example inputs and predictions. Chronological synthetic simulations and official UCI historical energy benchmark runs are stored under artifacts/. The real-data experiment uses a horizon-specific purge between chronological partitions so each fitted parameter, selection decision or interval calibration is available by the next prediction origin.

Independent tests cover numerical gradient checking, exact exhaustive small graph/battery scheduling oracles, corrupted snapshot rejection, historical cadence and origin, bounded API input, single-worker job lifecycle, and real MCP tool calls. The dashboard has a separate JavaScript DP with parity and infeasibility checks. Browser smoke test is optional; requires a usable Playwright Chromium installation. No external operational systems are controlled.

The report is intentionally experimental: synthetic results cannot be treated as performance on real buildings, and the historical industrial dataset is one site, not a real commercial portfolio.
