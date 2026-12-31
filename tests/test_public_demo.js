// Executes the exact inline JS delivered in docs/index.html.
// Uses a minimal DOM adapter, not a browser layout test.
const fs = require("node:fs"), vm = require("node:vm"), assert = require("node:assert/strict"), path=require("node:path");
const html = fs.readFileSync(path.join(__dirname,"../docs/index.html"),"utf8");
const data = html.match(/<script id="scenario-data" type="application\/json">([^<]+)<\/script>/)[1];
const js = html.match(/<script>\s*([\s\S]*?)<\/script>/)[1];
const elements={};
for(const tag of html.matchAll(/<[^>]+\bid="([^"]+)"[^>]*>/g)) {
 const value=tag[0].match(/\bvalue="([^"]*)"/)?.[1]??"";
 elements[tag[1]]={value,textContent:"",innerHTML:"",events:{},classList:{toggle(name,v){this[name]=v;}},addEventListener(name,fn){this.events[name]=fn;}};
}
elements["scenario-data"].textContent=data;
const sandbox=vm.createContext({document:{getElementById:id=>elements[id]},console,assert,setTimeout});
vm.runInContext(js,sandbox);
assert.match(elements.status.textContent,/Feasible terminal-SOC/);
assert.equal(elements.cost.textContent,"$8,487.83");
assert.equal((elements.rows.innerHTML.match(/<tr>/g)||[]).length,24);
assert.match(elements.loadchart.innerHTML,/Hourly demand and grid/);
assert.match(elements.socchart.innerHTML,/Battery state of charge/);
// Direct numerical parity against serialized native scenario.
const r=vm.runInContext("render().solved",sandbox),d=JSON.parse(data);
assert.ok(Math.abs(r.cost-d.nativeCost)<.001,"cost parity");
// At zero carbon weight, equally priced schedules can differ in emissions;
// do not require equality of the secondary outcomes.
assert.equal(r.soc.length,25);assert.equal(r.soc[0],r.soc.at(-1));
assert.ok(r.soc.every(x=>x>=0&&x<=220));assert.ok(r.soc.slice(1).every((v,i)=>Math.abs(v-r.soc[i])<=40));
// Exhaustive enumeration over all schedules of a tiny case supplies an independent optimum.
assert.ok(vm.runInContext(`(() => {
  const p={capacity:2,rate:2,eff:.8,weight:.3,cap:0},load=[2,2,2],tariff=[.1,.4,.3],carbon=[.3,.1,.2];
  let brute=Infinity;
  for(let a=0;a<=2;a++)for(let b=0;b<=2;b++) {
    const soc=[1,a,b,1],grid=load.map((v,i)=>{const d=soc[i+1]-soc[i];return v+(d>=0?d/p.eff:d*p.eff)});
    if(grid.some(x=>x<0))continue;
    brute=Math.min(brute,summarize(grid,tariff,carbon,p.weight).objective);
  }
  return Math.abs(optimize(load,tariff,carbon,p).objective-brute)<1e-10;
})()`,sandbox));
function submit(){elements.controls.events.submit({preventDefault(){}});}
elements.capacity.value="0";submit();
assert.ok(vm.runInContext("Math.abs(render().solved.cost-render().baseline.cost)<1e-9",sandbox));
elements.capacity.value="220";elements.mult.value="1.25";elements.carbon.value=".65";elements.peakprice.value="2";
elements.mult.events.input();assert.equal(elements["mult-v"].textContent,"1.25×");submit();
assert.notEqual(elements.cost.textContent,"$8,487.83");assert.match(elements.status.textContent,/Feasible/);
elements.mult.value="1";elements.carbon.value="0";elements.peakprice.value="1";elements.cap.value="2345";submit();
assert.match(elements.status.textContent,/cost difference is not comparable/);
assert.ok(vm.runInContext("render().solved.peak<=2345+1e-9",sandbox));
elements.cap.value="1";submit();assert.match(elements.status.textContent,/No feasible schedule/);assert.equal(elements.peak.textContent,"N/A");
assert.doesNotMatch(elements.rows.innerHTML,/NaN|undefined/);
console.log("PASS standalone demo: native objective parity, tiny exhaustive oracle, 24-hour table, SOC/rate invariants, change controls, no battery, cap comparison and infeasibility.");
