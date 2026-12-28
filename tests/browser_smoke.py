"""Optional browser QA for local demo, using only the project's loopback server."""
import subprocess, sys, time
from pathlib import Path
import httpx
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
def main():
    server=subprocess.Popen([sys.executable,"-m","apexgrid"],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                if httpx.get("http://127.0.0.1:8780/api/health",timeout=1,trust_env=False).json()["engine"]:break
            except Exception:time.sleep(.2)
        else:raise RuntimeError("Server did not start")
        with sync_playwright() as p:
            browser=p.chromium.launch(headless=True,args=["--no-sandbox","--disable-dev-shm-usage"])
            page=browser.new_page(viewport={"width":1440,"height":1000})
            errors=[];page.on("pageerror",lambda e:errors.append(str(e)))
            page.goto("http://127.0.0.1:8780/");page.wait_for_selector("#building")
            assert "LOCAL C++ ENGINE" in page.locator("#status").inner_text()
            page.locator("#building").select_option("5")
            assert "BLD-105" in page.locator("#building option:checked").inner_text()
            page.screenshot(path=str(ROOT/"local-data/dashboard-desktop.png"))
            page.locator("button[data-view=research]").click();page.locator("#predict").click();page.wait_for_function("document.querySelector('#prediction').textContent.includes('Native prediction')")
            page.locator("button[data-view=optimization]").click();page.locator("#scenario").select_option("tight")
            assert "Non-comparable" in page.locator("#scenarioresult").inner_text()
            page.locator("#browserrun").click();assert "Browser DP result" in page.locator("#browserresult").inner_text()
            page.locator("#browsercap").fill("1");page.locator("#browserrun").click()
            assert "No feasible" in page.locator("#browserresult").inner_text()
            page.locator("#whatif").click();page.wait_for_selector("#native_result .notice")
            assert "New synthetic run" in page.locator("#native_result").inner_text()
            page.locator("button[data-view=industrial]").click();page.locator("#horizon").select_option("240")
            assert "240 minutes" in page.locator("#horizon option:checked").inner_text()
            page.locator("button[data-view=provenance]").click();assert "Independent seed" in page.locator("#content").inner_text()
            page.set_viewport_size({"width":390,"height":844});page.locator("button[data-view=operations]").click()
            page.screenshot(path=str(ROOT/"local-data/dashboard-mobile.png"),full_page=True)
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1"),"mobile overflow"
            assert not errors,errors
            browser.close()
            print("PASS browser desktop/mobile, all five views, native inference, native simulation, browser feasible/infeasible DP, 240m dataset selection")
    finally:
        server.terminate();server.wait(timeout=10)
if __name__=="__main__":main()
