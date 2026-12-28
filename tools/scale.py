"""Run the maximum supported native synthetic configuration and report measured scale."""
import json,resource,subprocess,tempfile,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.validate_report import validate_report
def main():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"report.json";start=time.monotonic()
        subprocess.run([str(ROOT/"build/apexgrid"),"train","--seed","123","--buildings","40","--days","730","--trees","65","--output",str(path)],check=True,timeout=180)
        elapsed=time.monotonic()-start;rss=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        if sys.platform=="darwin":rss//=1024
        r=json.loads(path.read_text());validate_report(r)
        m=next(m for m in r["models"] if m["name"]==r["selected_model"])
        summary={"seed":123,"buildings":40,"days":730,"rows":r["dataset"]["rows"],"holdout_rows":r["dataset"]["test"],"selected_model":r["selected_model"],"normal_holdout_mae_kw":m["holdout_normal"]["mae"],"baseline_mae_kw":r["models"][0]["holdout_normal"]["mae"],"empirical_normal_coverage":r["uncertainty"]["holdout_normal_coverage"],"elapsed_seconds":elapsed,"peak_rss_kib":rss,"scope":"synthetic maximum CLI configuration measured locally"}
    (ROOT/"artifacts/scale_benchmark.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
