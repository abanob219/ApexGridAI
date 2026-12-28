"""Narrow typed bridge to the native C++ engine. No user supplied paths or shell."""
import json, math, subprocess
from pathlib import Path
from pydantic import BaseModel, Field, ConfigDict, model_validator
from typing import Literal
ROOT=Path(__file__).resolve().parents[1]
BINARY=ROOT/"build/apexgrid"
DEMO=ROOT/"web/demo.json"
SNAPSHOT=ROOT/"artifacts/model_snapshot.apx"

class WhatIf(BaseModel):
    model_config=ConfigDict(extra="forbid", allow_inf_nan=False)
    seed:int=Field(42, ge=0,le=2147483647)
    buildings:int=Field(12,ge=3,le=30)
    days:int=Field(120,ge=100,le=365)
    day:int=Field(119,ge=7,le=364)
    scenario:Literal["cost","carbon","peak","tight"]="cost"
    carbon_weight:float|None=Field(None,ge=0,le=2)
    grid_cap:float|None=Field(None,gt=0,le=1e6)
    @model_validator(mode="after")
    def valid_day(self):
        if self.day>=self.days: raise ValueError("day must precede the end of the simulation")
        return self

class TrainRequest(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False)
    seed:int=Field(42,ge=0,le=2147483647)
    buildings:int=Field(12,ge=3,le=30)
    days:int=Field(120,ge=100,le=365)
    trees:int=Field(65,ge=10,le=100)

class Prediction(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False)
    features:list[float]=Field(min_length=16,max_length=16)
    @model_validator(mode="after")
    def bounded(self):
        if any(not math.isfinite(v) or abs(v)>1e7 for v in self.features):
            raise ValueError("feature magnitude must be <= 10 million")
        return self

def read_json(path):
    return json.loads(path.read_text())

def run(args, timeout=75):
    if not BINARY.is_file(): raise RuntimeError("Native engine unavailable; run make")
    p=subprocess.run([str(BINARY),*map(str,args)],capture_output=True,text=True,timeout=timeout,check=False)
    if p.returncode: raise RuntimeError("Native engine rejected the request: "+p.stderr.strip()[:300])
    return json.loads(p.stdout)

def whatif(q:WhatIf):
    args=["simulate","--seed",q.seed,"--buildings",q.buildings,"--days",q.days,"--day",q.day,"--scenario",q.scenario]
    if q.carbon_weight is not None: args.extend(["--carbon-weight",q.carbon_weight])
    if q.grid_cap is not None: args.extend(["--grid-cap",q.grid_cap])
    return run(args)

def predict(q:Prediction):
    return run(["predict","--model",SNAPSHOT,"--features",",".join(map(str,q.features))])

def train(q:TrainRequest):
    return run(["train","--seed",q.seed,"--buildings",q.buildings,"--days",q.days,"--trees",q.trees])
