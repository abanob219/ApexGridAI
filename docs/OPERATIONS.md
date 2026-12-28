# Runbook

## Local workflows
1. Build with `make -j2 all`. C++20 compiler is required; no model provider or key needed.
2. Install dependencies: `python -m pip install -r requirements-mcp.txt` in a virtual environment.
3. Run `make test`. `make demo` retrains synthetic data, writes the report and snapshot, then exports the dashboard data file. In the initial checkout, real historical benchmark reports are already supplied.
4. Run `python -m apexgrid`; open http://127.0.0.1:8780. Terminate with Ctrl+C.

## API
| Endpoint | Method | Result |
|---|---|---|
| /api/health | GET | Backend, snapshot and benchmark availability |
| /api/report | GET | Measured static dashboard source |
| /api/whatif | POST | C++ seasonal forecast + min-cost flow + DP for controlled synthetic scenario |
| /api/predict | POST | Reload fixed synthetic snapshot; 16 features in documented order |
| /api/jobs | POST | Start single bounded training job, returns id/status |
| /api/jobs/{id} | GET | Job status and trained report or failure |

The server binds to loopback; accepted Host names are localhost/127.0.0.1 and testserver for tests. No arbitrary paths, user commands, file uploads, external network or shell execution. Numeric and enum controls are validated before native CLI execution. Training requests are bounded to 3–30 buildings, 100–365 days, 10–100 trees. Only one active training job and eight retained jobs; results are in memory and lost at restart. Subprocess timeout 75 seconds. Local API is **not production hardened**; do not expose it directly to the Internet. Hosted demo is static and does not route to the loopback server.

## MCP
For a local MCP-capable client, add a stdio server entry (adapt exact config schema for that client):

```json
{
  "mcpServers": {
    "apexgridai": {
      "command": "/absolute/path/to/ApexGridAI/.venv/bin/python",
      "args": ["-m", "mcp_bridge.server"],
      "cwd": "/absolute/path/to/ApexGridAI"
    }
  }
}
```

Client support for cwd varies; if unsupported, start from repository directory or use a local wrapper that cd's to it. On local stdio initialization, list tools to verify all five: compare_forecasters, building_forecast, industrial_benchmark, synthetic_scenario, example_prediction. Tools are read-only relative to external systems; simulation runs on the local CPU. No remote installation claimed.

## Reproduce optional historical dataset
`make real` explicitly downloads only the official UCI dataset, checks archive and raw CSV hashes, trains the 60-minute benchmark, and refreshes dashboard artifacts. `make stress` runs three independent synthetic seeds and three real horizons; requires the verified CSV. `make verify` checks tests, regenerates default synthetic report and validates invariants. Training runtimes are environment-specific.

## Failure handling
- Build not present: execute make all. No paid tooling.
- 422 validation error: review parameter constraints / exact schema in /docs.
- 429: wait for current job, then retry.
- Corrupt snapshot: regenerate via make demo; do not bypass the checksum.
- Missing browser runtime: install the optional Playwright browser locally if desired, or use dashboard runtime tests and the hosted demo.
- Infeasible scenario: review explicit served/shortfall and cap constraints; do not treat partial delivery as savings.

For a local headerless CSV of 16 feature columns: `./build/apexgrid predict-batch --model artifacts/model_snapshot.apx --input inputs.csv`. This reads at most 200,000 rows, returns JSON, and loads the snapshot only once. Run `python tools/inference_bench.py` for a reproducible performance test.
