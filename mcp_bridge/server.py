from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from apexgrid.native import DEMO, read_json, whatif, WhatIf, predict, Prediction
mcp=FastMCP("ApexGridAI",host="127.0.0.1",port=8790)
SAFE=ToolAnnotations(readOnlyHint=True,destructiveHint=False,openWorldHint=False,idempotentHint=True)
@mcp.tool(annotations=SAFE)
def compare_forecasters()->dict:
    """Measured synthetic benchmark: chronological split and holdout metrics."""
    r=read_json(DEMO)["synthetic"]
    return {k:r[k] for k in ("data_kind","dataset","selected_model","models","uncertainty","selection_policy")}
@mcp.tool(annotations=SAFE)
def building_forecast(building:int=0)->dict:
    """Return recorded 48 hour synthetic forecast for one building ID."""
    r=read_json(DEMO)["synthetic"]
    if not 0<=building<r["dataset"]["buildings"]: raise ValueError("invalid building")
    return {"scope":r["data_kind"],"samples":[x for x in r["forecast_samples"] if x["building"]==building]}
@mcp.tool(annotations=SAFE)
def industrial_benchmark()->dict:
    """Real historical UCI steel-industry energy benchmark (not facility control)."""
    d=read_json(DEMO)
    r=d["industrial"]
    return {k:r[k] for k in ("source","dataset_url","raw_records","forecast_horizon_minutes","selected_model","models","uncertainty","limitations")}
@mcp.tool(annotations=SAFE)
def synthetic_scenario(scenario:str="cost",carbon_weight:float=0.0)->dict:
    """Run a bounded native C++ synthetic scenario, with no real actions."""
    return whatif(WhatIf(scenario=scenario,carbon_weight=carbon_weight))
@mcp.tool(annotations=SAFE)
def example_prediction()->dict:
    """Load the saved C++ snapshot and run inference on its recorded example."""
    r=read_json(DEMO)["synthetic"]["example_prediction_input"]
    return {"native":predict(Prediction(features=r["features"])),"recorded":r["expected_prediction_kw"]}
if __name__=="__main__": mcp.run(transport="stdio")
