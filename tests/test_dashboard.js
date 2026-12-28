// Deterministic runtime tests for static view functions and browser DP without DOM/browser.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const demo=JSON.parse(fs.readFileSync('web/demo.json','utf8'));
const doc={querySelectorAll:()=>[],getElementById:()=>({}),};
const context=vm.createContext({console,document:doc,window:{addEventListener(){}},location:{hash:""},history:{replaceState(){}},fetch:()=>new Promise(()=>{}),demo,assert,AbortSignal});
vm.runInContext(fs.readFileSync('web/app.js','utf8'),context);
vm.runInContext(`
data=demo;report=demo.synthetic;
for(const v of [operations,research,optimization,industrial,provenance]){
 const html=v();
 assert.ok(html.length>500);
 assert.ok(!html.includes("undefined"),v.name+" rendered undefined");
 assert.ok(!html.includes("NaN"),v.name+" rendered NaN");
}
for(let i=0;i<report.dataset.buildings;i++){building=i;assert.ok(operations().includes("Normal MAE"))}
for(const s of report.scenarios){scenario=s.name;assert.ok(optimization().includes("Flexible demand"));if(!s.comparison_valid)assert.ok(optimization().includes("Non-comparable"));}
for(const h of demo.stress.industrial_horizons){horizon=h.minutes;assert.ok(industrial().includes(h.selected));}
const s=report.scenarios[0], r=browserBattery(s.optimized_schedule.combined_load,s.tariff,s.carbon,0,0);
assert.ok(r);assert.equal(r.soc[0],r.soc.at(-1));assert.ok(r.soc.every(x=>x>=0&&x<=220));
assert.ok(r.soc.slice(1).every((x,i)=>Math.abs(x-r.soc[i])<=40));
assert.equal(browserBattery(s.optimized_schedule.combined_load,s.tariff,s.carbon,0,1),null);
assert.ok(Math.abs(r.cost-s.optimized_grid.cost)<1e-3,"Independent browser/native cost parity");
`,context);
console.log("PASS all dashboard render functions, 12 building selectors, 4 optimization scenarios, 3 real horizons, browser DP feasibility and native objective parity");
