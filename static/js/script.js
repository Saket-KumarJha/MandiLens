const $ = (id) => document.getElementById(id);
let activeFilters = null;
let charts = {};

async function api(url) {
  const response = await fetch(url);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed");
  return data;
}
function toast(message) {
  const el=$("toast"); el.textContent=message; el.classList.add("show");
  setTimeout(()=>el.classList.remove("show"),2800);
}
function fmt(n){return Number(n).toLocaleString("en-IN");}
function dateFmt(s){return s ? new Date(s+"T00:00:00").toLocaleDateString("en-IN",{day:"2-digit",month:"short",year:"numeric"}) : "—";}
function showPage(name){
  document.querySelectorAll(".page").forEach(p=>p.classList.toggle("active",p.id===`page-${name}`));
  document.querySelectorAll(".nav-link").forEach(b=>b.classList.toggle("active",b.dataset.page===name));
  if(name==="evaluation") loadEvaluation();
}
document.querySelectorAll(".nav-link").forEach(b=>b.addEventListener("click",()=>showPage(b.dataset.page)));
document.querySelectorAll("[data-goto]").forEach(b=>b.addEventListener("click",()=>showPage(b.dataset.goto)));

function makeChart(id, config){
  if(charts[id]) charts[id].destroy();
  const ctx=$(id); if(ctx) charts[id]=new Chart(ctx,config);
}
const baseOptions={responsive:true,maintainAspectRatio:false,plugins:{legend:{labels:{color:"#66776c",usePointStyle:true,boxWidth:8,font:{family:"DM Sans"}}}},scales:{x:{ticks:{color:"#849188"},grid:{display:false}},y:{ticks:{color:"#849188"},grid:{color:"#edf1ee"}}}};

async function loadOverview(){
  const d=await api("/api/overview");
  $("metric-observations").textContent=fmt(d.observations);
  $("metric-mandis").textContent=fmt(d.mandi_series);
  $("metric-eligible").textContent=fmt(d.coverage_eligible);
  $("metric-regimes").textContent=d.selected_k;
  $("source-date").textContent=`Source period: ${dateFmt(d.first_date)} – ${dateFmt(d.latest_date)}`;
  $("model-k").textContent=d.selected_k;
  $("model-silhouette").textContent=Number(d.silhouette).toFixed(3);
  $("model-cutoff").textContent=dateFmt(d.training_cutoff);
  $("method-period").textContent=`${dateFmt(d.first_date)} – ${dateFmt(d.latest_date)}`;
  const age=Math.floor((new Date()-new Date(d.latest_date+"T00:00:00"))/86400000);
  $("freshness-warning").textContent=`Dataset ends ${dateFmt(d.latest_date)} (${age} days old). This is historical data, not a live mandi feed.`;
  $("freshness-warning").className="notice warning";
  $("eval-k").textContent=d.selected_k;
  $("eval-silhouette").textContent=Number(d.silhouette).toFixed(3);
  $("eval-cutoff").textContent=dateFmt(d.training_cutoff);
}
function setOptions(selectId,items){
  const el=$(selectId); el.innerHTML="";
  items.forEach(v=>{const o=document.createElement("option");o.value=v;o.textContent=v;el.appendChild(o);});
}
async function initFilters(){
  const states=(await api("/api/options/states")).states; setOptions("state-select",states);
  await updateDistricts();
  $("state-select").addEventListener("change",updateDistricts);
  $("district-select").addEventListener("change",updateMarkets);
  $("market-select").addEventListener("change",updateVarieties);
  $("variety-select").addEventListener("change",updateGrades);
}
async function updateDistricts(){setOptions("district-select",(await api(`/api/options/districts?state=${encodeURIComponent($("state-select").value)}`)).items);await updateMarkets();}
async function updateMarkets(){setOptions("market-select",(await api(`/api/options/markets?state=${encodeURIComponent($("state-select").value)}&district=${encodeURIComponent($("district-select").value)}`)).items);await updateVarieties();}
async function updateVarieties(){setOptions("variety-select",(await api(`/api/options/varieties?state=${encodeURIComponent($("state-select").value)}&district=${encodeURIComponent($("district-select").value)}&market=${encodeURIComponent($("market-select").value)}`)).items);await updateGrades();}
async function updateGrades(){setOptions("grade-select",(await api(`/api/options/grades?state=${encodeURIComponent($("state-select").value)}&district=${encodeURIComponent($("district-select").value)}&market=${encodeURIComponent($("market-select").value)}&variety=${encodeURIComponent($("variety-select").value)}`)).items);}
function filters(){
 return {state:$("state-select").value,district:$("district-select").value,market:$("market-select").value,variety:$("variety-select").value,grade:$("grade-select").value};
}
function queryString(obj){return new URLSearchParams(obj).toString();}

async function loadMarket(){
 try{
  const f=filters(); activeFilters=f;
  const d=await api("/api/market?"+queryString(f));
  $("market-results").classList.remove("hidden");$("market-empty").classList.add("hidden");
  $("selected-market-title").textContent=`${d.market}, ${d.district}, ${d.state}`;
  $("observation-date").textContent=dateFmt(d.latest_date);
  $("latest-price").textContent=`₹${fmt(d.latest_price)}`;
  $("latest-regime").textContent=d.regime;
  $("data-age").textContent=`${d.data_age_days} days`;
  const warn=$("market-freshness");
  warn.textContent=d.data_age_days>14?`Warning: latest record is ${d.data_age_days} days old. Do not interpret this as a live market price.`:`Latest available source observation is ${d.data_age_days} days old. Verify before making a market decision.`;
  makeChart("price-chart",{type:"line",data:{labels:d.price_dates.map(dateFmt),datasets:[{label:"Modal price",data:d.price_values,borderColor:"#23804d",backgroundColor:"#23804d20",fill:true,tension:.3,pointRadius:1.5}]},options:{...baseOptions,plugins:{legend:{display:false}}}});
  const colors=d.history_regimes.map(r=>r.includes("low")?"#4c91c2":"#278052");
  makeChart("regime-chart",{type:"scatter",data:{datasets:[{label:"Historical observations",data:d.history_dates.map((x,i)=>({x:x,y:d.history_prices[i]})),backgroundColor:colors,pointRadius:3}]},options:{...baseOptions,scales:{x:{type:"category",ticks:{display:false},grid:{display:false}},y:{ticks:{color:"#849188"},grid:{color:"#edf1ee"}}},plugins:{legend:{display:false}}}});
  toast("Market analysis loaded");
 }catch(e){toast(e.message);}
}
$("load-market").addEventListener("click",loadMarket);

async function loadOutcomes(){
 if(!activeFilters){toast("Open Mandi explorer and analyse a market first.");return;}
 try{
  const q={...activeFilters,regime:$("outcome-regime").value,horizon:$("outcome-horizon").value};
  const d=await api("/api/outcomes?"+queryString(q));
  $("outcome-results").classList.remove("hidden");
  if(!d.summary.length){$("outcome-metrics").innerHTML="<div class='panel'>No matched historical outcomes for this market and filter selection.</div>";$("outcome-table").innerHTML="";return;}
  $("outcome-metrics").innerHTML=d.summary.map(s=>`<article class="metric"><label>${s.horizon_days}-day horizon</label><strong>${s.median_change_pct>0?"+":""}${s.median_change_pct}%</strong><small>${s.cases.toLocaleString()} matched cases · ${s.higher_price_pct}% later higher</small></article>`).join("");
  const all=d.rows;
  makeChart("outcome-chart",{type:"bar",data:{labels:all.slice(0,80).map(r=>dateFmt(r.sale_date)),datasets:[{label:"Gross change (%)",data:all.slice(0,80).map(r=>r.change_pct),backgroundColor:all.slice(0,80).map(r=>r.change_pct>=0?"#4a9b6b":"#d58b70"),borderRadius:3}]},options:{...baseOptions,plugins:{legend:{display:false}}}});
  $("outcome-table").innerHTML=all.slice(0,100).map(r=>`<tr><td>${dateFmt(r.sale_date)}</td><td>₹${fmt(r.sale_price)}</td><td>${dateFmt(r.future_date)}</td><td>₹${fmt(r.future_price)}</td><td class="${r.change_pct>=0?"positive":"negative"}">${r.change_pct>0?"+":""}${r.change_pct}%</td><td>${r.outcome}</td></tr>`).join("");
 }catch(e){toast(e.message);}
}
$("load-outcomes").addEventListener("click",loadOutcomes);

async function loadEvaluation(){
 try{
  const d=await api("/api/evaluation");
  const allMetrics=d.algorithm_metrics||[];
  const summary=d.algorithm_comparison||{};
  const best=summary;
  const fmtMetric=v=>v===null||v===undefined||Number.isNaN(Number(v))?"—":Number(v).toFixed(4);
  const fmtPct=v=>v===null||v===undefined?"—":Number(v).toFixed(2)+"%";
  const bestRows=[
    {key:"kmeans_best_internal",prefix:"km",label:"K-Means"},
    {key:"dbscan_best_internal",prefix:"db",label:"DBSCAN"},
    {key:"agglomerative_best_internal",prefix:"agg",label:"Agglomerative"}
  ];
  bestRows.forEach(item=>{
    const b=best[item.key]||{};
    const set=(id,value)=>{const el=$(id);if(el)el.textContent=value;};
    set(item.prefix+"-sil",fmtMetric(b.silhouette));
    set(item.prefix+"-dbi",fmtMetric(b.davies_bouldin));
    set(item.prefix+"-clusters",b.n_clusters??"—");
    set(item.prefix+"-noise",fmtPct(b.noise_pct??0));
    let config=b.configuration||"";
    if(item.prefix==="db" && b.eps!==undefined) config=`eps=${Number(b.eps).toFixed(4)}, min_samples=${b.min_samples}`;
    if(item.prefix==="agg" && b.linkage) config=`linkage=${b.linkage}, clusters=${b.n_clusters_requested}`;
    set(item.prefix+"-best-config",`Best tested configuration: ${config||"Not available"}`);
  });
  const groups={
    "K-Means":{body:"kmeans-detail-table",rows:allMetrics.filter(x=>x.algorithm==="K-Means")},
    "DBSCAN":{body:"dbscan-detail-table",rows:allMetrics.filter(x=>x.algorithm==="DBSCAN")},
    "Agglomerative":{body:"agg-detail-table",rows:allMetrics.filter(x=>x.algorithm==="Agglomerative")}
  };
  Object.entries(groups).forEach(([name,g])=>{
    const body=$(g.body); if(!body)return;
    body.innerHTML=g.rows.map(x=>{
      const cols=name==="DBSCAN"
        ? `<td>${x.configuration}</td><td>${x.n_clusters}</td><td>${fmtPct(x.noise_pct)}</td><td>${fmtMetric(x.silhouette)}</td><td>${fmtMetric(x.davies_bouldin)}</td>`
        : `<td>${x.configuration}</td><td>${x.n_clusters}</td><td>${fmtMetric(x.silhouette)}</td><td>${fmtMetric(x.davies_bouldin)}</td>`;
      return `<tr>${cols}</tr>`;
    }).join("")||`<tr><td colspan="${name==="DBSCAN"?5:4}">No evaluation rows found. Run python train.py.</td></tr>`;
  });
  const chartLabels=["K-Means","DBSCAN","Agglomerative"];
  const bestValues=[summary.kmeans_best_internal,summary.dbscan_best_internal,summary.agglomerative_best_internal];
  makeChart("algorithm-silhouette-chart",{type:"bar",data:{labels:chartLabels,datasets:[{label:"Silhouette (higher is better)",data:bestValues.map(x=>x?.silhouette??null),backgroundColor:["#4b9566","#5793bc","#9a80bd"],borderRadius:6}]},options:{...baseOptions,scales:{...baseOptions.scales,y:{...baseOptions.scales.y,suggestedMin:0,suggestedMax:1}}}});
  makeChart("algorithm-dbi-chart",{type:"bar",data:{labels:chartLabels,datasets:[{label:"Davies–Bouldin (lower is better)",data:bestValues.map(x=>x?.davies_bouldin??null),backgroundColor:["#4b9566","#5793bc","#9a80bd"],borderRadius:6}]},options:baseOptions});
  makeChart("candidate-chart",{type:"line",data:{labels:(d.elbow_curve||[]).map(x=>`K = ${x.k}`),datasets:[{label:"K-Means inertia",data:(d.elbow_curve||[]).map(x=>x.inertia),borderColor:"#4b9566",backgroundColor:"#4b956620",tension:.2}]},options:baseOptions});
  const metricBody=$("algorithm-metrics-table");
  if(metricBody) metricBody.innerHTML=(d.algorithm_metrics||[]).map(x=>`<tr><td>${x.algorithm}</td><td>${x.configuration}</td><td>${x.n_clusters}</td><td>${x.noise_pct==null?"—":Number(x.noise_pct).toFixed(1)+"%"}</td><td>${x.silhouette==null?"Not defined":Number(x.silhouette).toFixed(3)}</td><td>${x.davies_bouldin==null?"Not defined":Number(x.davies_bouldin).toFixed(3)}</td></tr>`).join("") || "<tr><td colspan='6'>Run python train.py to generate algorithm comparison.</td></tr>";
  const notes=$("algorithm-notes");
  if(notes){const a=d.algorithm_comparison||{}; notes.textContent=`Shared comparison sample: ${a.sample_size||"—"} observations. Silhouette: higher is better. Davies–Bouldin: lower is better. DBSCAN scores exclude noise observations; compare noise percentage and metric coverage before interpreting its scores. These are internal metrics, not proof of temporal stability or farmer usefulness.`;}
  makeChart("separation-chart",{type:"bar",data:{labels:d.separation.map(x=>x.regime),datasets:[{label:"Median modal price",data:d.separation.map(x=>x.median_price),backgroundColor:["#5793bc","#4b9566"],borderRadius:6}]},options:baseOptions});
  const balanceBody=$("cluster-balance-table");
  if(balanceBody) balanceBody.innerHTML=(d.balance||[]).map(x=>`<tr><td>${x.regime}</td><td>${fmt(x.observations)}</td><td>${Number(x.share_pct).toFixed(2)}%</td></tr>`).join("") || "<tr><td colspan='3'>Run python train.py to generate this report.</td></tr>";
  const stabilityBody=$("year-stability-table");
  if(stabilityBody) stabilityBody.innerHTML=(d.yearly||[]).map(x=>`<tr><td>${x.Year}</td><td>${x.regime}</td><td>${Number(x.regime_share_pct).toFixed(2)}%</td><td>₹${fmt(x.median_price)}</td><td>${x.median_price_change_pct_vs_prior_year==null?"—":Number(x.median_price_change_pct_vs_prior_year).toFixed(1)+"%"}</td></tr>`).join("") || "<tr><td colspan='5'>No year-wise report available.</td></tr>";
  const baselineBody=$("baseline-table");
  if(baselineBody) baselineBody.innerHTML=(d.baseline_summary||[]).map(x=>`<tr><td>${x.Baseline_Band}</td><td>${fmt(x.observations)}</td><td>₹${fmt(x.median_price)}</td><td>₹${fmt(x.mean_price)}</td></tr>`).join("") || "<tr><td colspan='4'>Run python train.py to generate this report.</td></tr>";
 }catch(e){console.error(e);}
}
(async function init(){
 try{await loadOverview();await initFilters();}catch(e){toast("Could not load dashboard: "+e.message);console.error(e);}
})();
