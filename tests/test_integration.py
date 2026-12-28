import asyncio,json,subprocess,tempfile,time,unittest
from pathlib import Path
from fastapi.testclient import TestClient
from apexgrid.native import ROOT, BINARY, DEMO, SNAPSHOT
from apexgrid.server import app
from tools.validate_report import validate_report,validate_real
class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=json.loads(DEMO.read_text());cls.report=cls.data["synthetic"];cls.client=TestClient(app)
    def cli(self,*args):return subprocess.run([str(BINARY),*map(str,args)],capture_output=True,text=True,timeout=90)
    def test_report_invariants(self):validate_report(self.report);validate_real(self.data["industrial"])
    def test_snapshot(self):
        sample=self.report["example_prediction_input"];r=self.cli("predict","--model",SNAPSHOT,"--features",",".join(map(str,sample["features"])))
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertAlmostEqual(json.loads(r.stdout)["predicted_kw"],sample["expected_prediction_kw"],places=6)
    def test_batch_inference(self):
        sample=self.report["example_prediction_input"];line=",".join(map(str,sample["features"]))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"batch.csv";path.write_text((line+"\n")*100)
            r=self.cli("predict-batch","--model",SNAPSHOT,"--input",path)
            self.assertEqual(r.returncode,0,r.stderr)
            out=json.loads(r.stdout)
            self.assertEqual(out["rows"],100)
            self.assertTrue(all(abs(x-sample["expected_prediction_kw"])<1e-6 for x in out["predicted_kw"]))
            path.write_text(line+",\n")
            self.assertEqual(self.cli("predict-batch","--model",SNAPSHOT,"--input",path).returncode,2)
    def test_corrupt_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"corrupt";raw=bytearray(SNAPSHOT.read_bytes());raw[-1]^=1;path.write_bytes(raw)
            r=self.cli("predict","--model",path,"--features",",".join(["1"]*16))
            self.assertNotEqual(r.returncode,0);self.assertIn("checksum",r.stderr)
    def test_cli_errors(self):
        for args in [("train","--days",10),("train","--trees",1),("simulate","--scenario","unknown"),("simulate","--day",999),("simulate","--carbon-weight","nan"),("train","--seed",1,"--seed",2),("predict","--model",SNAPSHOT,"--features","nan")]:
            self.assertEqual(self.cli(*args).returncode,2,args)
    def test_api_health(self):
        h=self.client.get("/api/health");self.assertEqual(h.status_code,200);self.assertTrue(h.json()["engine"])
        self.assertEqual(self.client.get("/api/health",headers={"host":"example.net"}).status_code,400)
    def test_api_predict(self):
        q=self.report["example_prediction_input"];r=self.client.post("/api/predict",json={"features":q["features"]})
        self.assertEqual(r.status_code,200,r.text);self.assertAlmostEqual(r.json()["predicted_kw"],q["expected_prediction_kw"],places=6)
        self.assertEqual(self.client.post("/api/predict",json={"features":[1]*15}).status_code,422)
    def test_api_simulate(self):
        r=self.client.post("/api/whatif",json={"scenario":"tight","grid_cap":1});self.assertEqual(r.status_code,200,r.text)
        s=r.json()["scenario"];self.assertFalse(s["comparison_valid"]);self.assertFalse(s["optimized_grid"]["feasible"])
        for bad in [{"day":120,"days":120},{"days":99},{"scenario":"other"},{"carbon_weight":3},{"extra":"path"}]:
            self.assertEqual(self.client.post("/api/whatif",json=bad).status_code,422)
    def test_static(self):
        for f in ("/","/style.css","/app.js","/demo.json","/api/report"):self.assertEqual(self.client.get(f).status_code,200)
        self.assertEqual(self.client.get("/secret").status_code,404)
    def test_training_job(self):
        r=self.client.post("/api/jobs",json={"seed":19,"buildings":3,"days":100,"trees":10})
        self.assertEqual(r.status_code,202,r.text);jid=r.json()["id"]
        self.assertEqual(self.client.post("/api/jobs",json={}).status_code,429)
        deadline=time.monotonic()+40
        while time.monotonic()<deadline:
            j=self.client.get("/api/jobs/"+jid).json()
            if j["status"] in ("complete","failed"):break
            time.sleep(.1)
        self.assertEqual(j["status"],"complete",j)
        validate_report(j["result"])
        self.assertEqual(self.client.get("/api/jobs/unknown").status_code,404)
class MCPTest(unittest.TestCase):
    def test_protocol_stdio(self):
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError:self.skipTest("Optional MCP dependency")
        async def run():
            import sys
            async with stdio_client(StdioServerParameters(command=sys.executable,args=["-m","mcp_bridge.server"],cwd=str(ROOT))) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize();result=await session.list_tools()
                    self.assertEqual(len(result.tools),5)
                    self.assertTrue(all(t.annotations.readOnlyHint for t in result.tools))
                    for name,args in [("compare_forecasters",{}),("building_forecast",{"building":0}),("industrial_benchmark",{}),("synthetic_scenario",{"scenario":"carbon"}),("example_prediction",{})]:
                        r=await session.call_tool(name,args);self.assertFalse(r.isError,(name,r))
        asyncio.run(run())
if __name__=="__main__":unittest.main()
