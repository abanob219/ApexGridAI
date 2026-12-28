"""Local loopback API. Static demo works independently of native backend."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import threading, time, uuid
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse
from .native import ROOT, BINARY, DEMO, SNAPSHOT, WhatIf, TrainRequest, Prediction, read_json, whatif, predict, train
app=FastAPI(title="ApexGridAI native lab",version="1.0.0")
app.add_middleware(TrustedHostMiddleware,allowed_hosts=["127.0.0.1","localhost","testserver"])
pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="native-training")
jobs=OrderedDict()
lock=threading.Lock()
native_slot=threading.BoundedSemaphore(2)
def invoke(fn, request):
    if not native_slot.acquire(blocking=False): raise HTTPException(429,"Native engine busy")
    try: return fn(request)
    except Exception as exc: raise HTTPException(422,str(exc)[:350]) from exc
    finally: native_slot.release()
@app.get("/api/health")
def health():
    return {"mode":"local-native","engine":BINARY.is_file(),"snapshot":SNAPSHOT.is_file(),"report":DEMO.is_file(),"scope":"advisory simulations only"}
@app.get("/api/report")
def report(): return read_json(DEMO)
@app.post("/api/whatif")
def simulate(q:WhatIf): return invoke(whatif,q)
@app.post("/api/predict")
def inference(q:Prediction): return invoke(predict,q)
@app.post("/api/jobs",status_code=202)
def start(q:TrainRequest):
    with lock:
        if any(j["status"] in ("queued","running") for j in jobs.values()):
            raise HTTPException(429,"A training job is already active")
        while len(jobs)>=8: jobs.popitem(last=False)
        jid=uuid.uuid4().hex; jobs[jid]={"status":"queued","request":q.model_dump(),"created_at":time.time()}
    def execute():
        with lock: jobs[jid]["status"]="running"
        try:
            with native_slot: result=train(q)
            with lock: jobs[jid].update(status="complete",result=result)
        except Exception as exc:
            with lock: jobs[jid].update(status="failed",error=str(exc)[:350])
    pool.submit(execute)
    return {"id":jid,"status":"queued"}
@app.get("/api/jobs/{jid}")
def get_job(jid:str):
    with lock:
        if jid not in jobs: raise HTTPException(404,"Unknown job")
        return dict(jobs[jid])
@app.get("/")
def index(): return FileResponse(ROOT/"web/index.html")
@app.get("/{asset}")
def asset(asset:str):
    if asset not in {"style.css","app.js","demo.json"}: raise HTTPException(404,"Unknown asset")
    return FileResponse(ROOT/"web"/asset)
