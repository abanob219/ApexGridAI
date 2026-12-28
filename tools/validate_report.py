"""Assert experiment invariants, rather than claim all models outperform baseline."""
import json, math, sys
from pathlib import Path
def walk(x):
    if isinstance(x, float): assert math.isfinite(x)
    elif isinstance(x, list):
        for v in x:walk(v)
    elif isinstance(x, dict):
        for v in x.values():walk(v)
def validate_report(r):
    walk(r)
    d=r["dataset"];assert d["train"]+d["calibration"]+d["test"]==d["rows"]
    assert d["normal_test"]+d["test_fault_rows"]==d["test"]
    assert d["selection_normal_rows"]+d["conformal_normal_rows"]<=d["calibration"]
    assert d["train_end_day_exclusive"]<d["validation_end_day_exclusive"]
    assert min(r["models"],key=lambda x:x["calibration_normal"]["mae"])["name"]==r["selected_model"]
    assert len(r["feature_names"])==16 and len(r["example_prediction_input"]["features"])==16
    assert r["neural"]["gradient_check_max_abs"]<1e-6
    for k in ("holdout_normal_coverage","holdout_all_coverage"):assert 0<=r["uncertainty"][k]<=1
    for x in r["forecast_samples"]:
        assert x["day"]>=d["validation_end_day_exclusive"] and x["lower_kw"]<=x["forecast_kw"]<=x["upper_kw"]
    for s in r["scenarios"]:
        assert s["allocation_verified"]
        a=s["optimized_schedule"];assert a["served_kwh"]+a["shortfall_kwh"]==a["requested_kwh"]
        assert a["feasible"]==(a["shortfall_kwh"]==0)
        g=s["optimized_grid"]
        if g["feasible"]:
            assert s["battery_verified"] and len(g["grid_load"])==24
            assert abs(g["state_of_charge"][0]-g["state_of_charge"][-1])<1e-8
        if s["comparison_valid"]:assert s["baseline_schedule"]["feasible"] and a["feasible"] and g["feasible"] and s["baseline_grid"]["feasible"]
def validate_real(r):
    walk(r);assert r["raw_records"]==35040
    assert min(r["models"],key=lambda x:x["selection"]["mae_kwh"])["name"]==r["selected_model"]
    from datetime import datetime
    for a,b in (("training_last_target","selection_first_origin"),("selection_last_target","conformal_first_origin"),("conformal_last_target","holdout_first_origin")):
        assert datetime.fromisoformat(r[a])<=datetime.fromisoformat(r[b]),(a,b)
    assert r["purged_boundary_rows"]==3*(r["forecast_horizon_minutes"]//15-1)
    for t in r["trace"]:
        delta=datetime.fromisoformat(t["timestamp"])-datetime.fromisoformat(t["origin"])
        assert delta.total_seconds()==60*r["forecast_horizon_minutes"]
        assert t["timestamp"]>=r["first_holdout_timestamp"]
    assert 0<=r["uncertainty"]["holdout_coverage"]<=1
if __name__=="__main__":
    p=Path(sys.argv[1] if len(sys.argv)>1 else "artifacts/report.json")
    validate_report(json.loads(p.read_text()));validate_real(json.loads((p.parent/"real_benchmark.json").read_text()))
    for name in ("scale_benchmark","inference_benchmark"):
        path=p.parent/(name+".json")
        if path.exists():
            d=json.loads(path.read_text());walk(d)
            if name=="scale_benchmark":
                assert d["rows"]==d["buildings"]*(d["days"]-7)*24
                assert d["elapsed_seconds"]>0 and d["peak_rss_kib"]>0
            else:
                assert d["predictions_per_run"]==100000 and len(d["elapsed_seconds"])==3
                assert math.isclose(d["median_rows_per_second"],d["predictions_per_run"]/d["median_seconds"],rel_tol=1e-9)
    print("Verified synthetic and real-data chronology, finite metrics, selection, capacity, SOC and optional performance reports")
