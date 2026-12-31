"""Optional browser smoke test for the standalone demo.

Run: python tests/public_demo_smoke.py
Install Playwright and Chromium first (system Chromium is supported).
No server, network access or external data needed.
"""
from pathlib import Path
import shutil

from playwright.sync_api import sync_playwright

URL = (Path(__file__).resolve().parents[1] / "docs/index.html").as_uri()

with sync_playwright() as p:
    executable = shutil.which("chromium") or shutil.which("chromium-browser")
    launch_options = {"executable_path": executable} if executable else {}
    browser = p.chromium.launch(headless=True, **launch_options)
    page = browser.new_page(viewport={"width": 1366, "height": 900})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(URL)
    assert "Feasible terminal-SOC" in page.locator("#status").inner_text()
    assert page.locator("#rows tr").count() == 24
    assert page.locator("#cost").inner_text() == "$8,487.83"
    cost_delta = page.evaluate("() => Math.abs(render().solved.cost-recorded.nativeCost)")
    assert cost_delta < .001, f"Native/browser objective parity: {cost_delta}"
    # Equal-cost trajectories can differ in secondary metrics at zero carbon weight.
    # Exhaustive oracle on a tiny, three-hour problem: every 3-state sequence.
    assert page.evaluate("""() => {
      const p={capacity:2,rate:2,eff:0.8,weight:0.3,cap:0},load=[2,2,2],
          tariff=[.1,.4,.3],carbon=[.3,.1,.2];
      let brute=Infinity;
      for(let a=0;a<=2;a++) for(let b=0;b<=2;b++){
        const soc=[1,a,b,1];
        const grid=load.map((v,i)=>{const d=soc[i+1]-soc[i];return v+(d>=0?d/p.eff:d*p.eff)});
        if(grid.some(x=>x<0))continue;
        brute=Math.min(brute,summarize(grid,tariff,carbon,p.weight).objective);
      }
      return Math.abs(optimize(load,tariff,carbon,p).objective-brute)<1e-10;
    }""")
    # Zero capacity is equivalent to the no-battery reference.
    page.locator("#capacity").evaluate("(el)=>{el.value=0;el.dispatchEvent(new Event('input',{bubbles:true}))}")
    page.locator("#solve").click()
    assert page.evaluate("() => Math.abs(render().solved.cost-render().baseline.cost)<1e-9")
    # Change demand and carbon price; actual computed output changes.
    page.locator("#reset").click()
    page.wait_for_function("document.querySelector('#cost').textContent==='$8,487.83'")
    page.locator("#mult").evaluate("(el)=>{el.value=1.25;el.dispatchEvent(new Event('input',{bubbles:true}))}")
    page.locator("#carbon").evaluate("(el)=>{el.value=0.65;el.dispatchEvent(new Event('input',{bubbles:true}))}")
    page.locator("#peakprice").evaluate("(el)=>{el.value=2;el.dispatchEvent(new Event('input',{bubbles:true}))}")
    page.locator("#solve").click()
    assert page.locator("#cost").inner_text() != "$8,487.83"
    assert "Feasible" in page.locator("#status").inner_text()
    # A cap that blocks the baseline but can be served by discharge.
    page.locator("#reset").click()
    page.wait_for_function("document.querySelector('#cost').textContent==='$8,487.83'")
    page.locator("#cap").fill("2345")
    page.locator("#solve").click()
    assert "cost difference is not comparable" in page.locator("#status").inner_text()
    assert page.evaluate("() => render().solved.peak<=2345+1e-9")
    # A cap too tight rejects both and hides computed outcome.
    page.locator("#cap").fill("1")
    page.locator("#solve").click()
    assert "No feasible schedule" in page.locator("#status").inner_text()
    assert page.locator("#peak").inner_text() == "N/A"
    # Mobile layout and reset: no horizontal page overflow.
    page.set_viewport_size({"width": 390, "height": 844})
    page.locator("#reset").click()
    page.wait_for_function("document.querySelector('#cost').textContent==='$8,487.83'")
    assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
    assert not errors, errors
    browser.close()
print("PASS standalone demo: default native parity, exhaustive oracle, changed controls, zero battery, cap-constrained and infeasible schedules, mobile layout; no uncaught page errors.")
