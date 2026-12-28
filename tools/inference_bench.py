"""Measured batch throughput for a preloaded native snapshot; includes file and JSON overhead."""
import json,subprocess,tempfile,time,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    r=json.loads((ROOT/"artifacts/report.json").read_text())
    base=r["example_prediction_input"]["features"];n=100000
    with tempfile.TemporaryDirectory() as tmp:
        file=Path(tmp)/"features.csv"
        with file.open("w") as out:
            for i in range(n):
                x=list(base);x[0]+=(i%31-15)*.1;x[1]=x[0]**2
                out.write(",".join(map(str,x))+"\n")
        elapsed=[];last=None
        for i in range(3):
            start=time.perf_counter()
            p=subprocess.run([str(ROOT/"build/apexgrid"),"predict-batch","--model",str(ROOT/"artifacts/model_snapshot.apx"),"--input",str(file)],capture_output=True,check=True,timeout=30)
            dur=time.perf_counter()-start;v=json.loads(p.stdout)
            assert v["rows"]==n and len(v["predicted_kw"])==n
            assert all(x>=0 for x in v["predicted_kw"])
            assert last is None or last==v["predicted_kw"]
            last=v["predicted_kw"];elapsed.append(dur)
        med=statistics.median(elapsed)
    report={"model":v["model"],"predictions_per_run":n,"elapsed_seconds":elapsed,"median_seconds":med,"median_rows_per_second":n/med,"scope":"fixed synthetic snapshot; in-process model reuse, includes CSV parse and JSON output; CPU/environment specific"}
    (ROOT/"artifacts/inference_benchmark.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
