"""Build static dashboard input entirely from native run artifacts."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def read(name):
    return json.loads((ROOT / name).read_text())
def main():
    report = read("artifacts/report.json")
    real = read("artifacts/real_benchmark.json")
    stress_path = ROOT / "artifacts/stress_benchmarks.json"
    stress = json.loads(stress_path.read_text()) if stress_path.exists() else None
    data = {"schema_version":1,"synthetic":report,"industrial":real,"stress":stress}
    for name in ("scale_benchmark","inference_benchmark"):
        path=ROOT/"artifacts"/(name+".json")
        if path.exists():data[name]=json.loads(path.read_text())
    (ROOT / "web/demo.json").write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    print("Dashboard data exported from compiled native reports.")
if __name__ == "__main__":
    main()
