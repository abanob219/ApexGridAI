"""Reproduce independent synthetic seeds and 3 real forecast horizons."""
import argparse, json, subprocess, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(path): return json.loads(Path(path).read_text())
def run(args, out):
    subprocess.run([str(ROOT/"build/apexgrid"), *args, "--output",str(out)],check=True,timeout=120)
    return read(out)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,default=ROOT/"local-data/Steel_industry_data.csv")
    p.add_argument("--reuse",action="store_true",help="aggregate existing measured local runs")
    args=p.parse_args()
    seeds=[]
    horizons=[]
    with tempfile.TemporaryDirectory() as tmp:
        for s in (42,17,99):
            source=ROOT/("artifacts/report.json" if s==42 else f"local-data/seed{s}.json")
            r=read(source) if args.reuse else run(["train","--seed",str(s)],Path(tmp)/f"seed{s}.json")
            assert r["seed"]==s
            m=next(x for x in r["models"] if x["name"]==r["selected_model"])
            seeds.append(dict(seed=s,rows=r["dataset"]["rows"],holdout=r["dataset"]["test"],selected=r["selected_model"],selected_mae=m["holdout_normal"]["mae"],baseline_mae=r["models"][0]["holdout_normal"]["mae"],coverage=r["uncertainty"]["holdout_normal_coverage"],fault_f1={k["name"]:k["holdout"]["f1"] for k in r["fault_detection"]},runtime_ms=r["training_runtime_ms"]))
        for h in (1,4,16):
            source=ROOT/("artifacts/real_benchmark.json" if h==4 else f"local-data/real{h*15}.json")
            r=read(source) if args.reuse else run(["benchmark-real","--input",str(args.input.resolve()),"--horizon-steps",str(h)],Path(tmp)/f"real{h}.json")
            assert r["forecast_horizon_minutes"]==15*h
            horizons.append(dict(minutes=h*15,records=r["raw_records"],holdout=r["holdout_rows"],selected=r["selected_model"],models=r["models"],uncertainty=r["uncertainty"],trace=r["trace"],purged_boundary_rows=r["purged_boundary_rows"],training_last_target=r["training_last_target"],selection_first_origin=r["selection_first_origin"],selection_last_target=r["selection_last_target"],conformal_first_origin=r["conformal_first_origin"],conformal_last_target=r["conformal_last_target"],holdout_first_origin=r["holdout_first_origin"],runtime_ms=r["runtime_ms"]))
    out={"synthetic_seeds":seeds,"industrial_horizons":horizons,"scope":"Measured independent native training runs; no cross-seed/horizon averaging or holdout model selection."}
    (ROOT/"artifacts/stress_benchmarks.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print("Recorded",len(seeds),"seeds and",len(horizons),"forecast horizons")
if __name__=="__main__":main()
