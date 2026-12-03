"use strict";
const $ = id => document.getElementById(id);
const fmt = n => Number(n).toLocaleString("en-US");
const pct = (n, total) => (100 * n / total).toFixed(2) + "%";
const esc = x => String(x ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const date = (x, time=false) => new Intl.DateTimeFormat("en-GB", {timeZone:"UTC",day:"2-digit",
    month:"short",year:"numeric",...(time ? {hour:"2-digit",minute:"2-digit",hourCycle:"h23"} : {})}).format(new Date(x));
const phaseName = x => x.replaceAll("_"," ").replace("CounterWave","Counterwave").replace("PostCrisis","Post-crisis");
const human = x => x.replaceAll("_", " ");
const voteName = x => x === "yes" ? "Recommended" : "Not Recommended";
const icons = {
  up:"M7 10v11H3V10z M10 21V10l5-7c2 0 2 2 2 3l-1 4h4a2 2 0 0 1 2 2l-2 7a3 3 0 0 1-3 2z",
  calendar:"M4 5h16v15H4z M4 10h16 M8 3v4 M16 3v4",
  search:"M16 16l5 5 M18 10a8 8 0 1 1-16 0 8 8 0 1 1 16 0",
  filter:"M3 6h18 M3 12h18 M3 18h18 M8 4v4 M16 10v4 M9 16v4",
  cursor:"M5 3l14 10-7 1-3 7z",
  user:"M12 13a4 4 0 1 0 0-8 4 4 0 0 0 0 8 M4 21a8 7 0 0 1 16 0",
  smile:"M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M7 14q5 7 10 0 M8 9h1 M15 9h1"
};
function icon(name) {
  const thumb = name === "up" || name === "down";
  return '<svg class="ico" viewBox="0 0 24 24" aria-hidden="true" fill="' + (thumb ? "currentColor" : "none") +
    '" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="' + (thumb ? 0 : 1.6) + '"><path d="' +
    icons[name === "down" ? "up" : name] + '"' + (name === "down" ? ' transform="rotate(180 12 12)"' : "") + '/></svg>';
}
function dl(entries) {
  return '<dl class="detail-grid">' + entries.map(([key,val]) =>
    '<dt>'+esc(key)+'</dt><dd>'+esc(val ?? "Unavailable")+'</dd>').join("") + '</dl>';
}
async function api(path, params={}) {
  const res = await fetch("/api/"+path+"?"+new URLSearchParams(params));
  if (!res.ok) throw Error("Could not load " + path + " (HTTP " + res.status + ").");
  return res.json();
}
function fail(error) { $("error").hidden=false; $("error").textContent=error.message; }
const defaults = {q:"",phase:"",vote:"",bucket:"",sentiment:"",stance:"",predicted:"",start:"",end:"",sort:"new",page:1};
let state={...defaults}, view="reviews", mode="daily", meta, rawPage=1, request=0, searchTimer;
let chartReady=false;
function sync() {
  for (const id of ["q","phase","vote","bucket","sentiment","stance","predicted","sort"]) $(id).value=state[id];
}
function choose(values, reset=false) {
  clearTimeout(searchTimer);
  state={...(reset ? defaults : state),page:1,...values};
  sync();
  refresh().catch(fail);
}
function options(id, pairs) {
  $(id).replaceChildren(...pairs.map(([value,label]) => new Option(label,value)));
}
function changeView(next) {
  view=next;
  for (const id of ["reviews","analysis","raw"]) $(id).hidden = id !== next;
  document.querySelectorAll("[data-view]").forEach(b=>{
    if(b.dataset.view===next) b.setAttribute("aria-current","page"); else b.removeAttribute("aria-current");
  });
  $("location").textContent={reviews:"Customer reviews",analysis:"Project analysis",raw:"Raw data"}[next];
  if(next==="analysis") requestAnimationFrame(()=>drawAnalysisCharts().catch(fail));
  if(next==="reviews" && chartReady) requestAnimationFrame(()=>Plotly.Plots.resize($("chart")));
  refresh().catch(fail);
}
function drill(values) {
  clearTimeout(searchTimer);
  state={...defaults,...values};
  sync(); changeView("reviews");
  document.querySelector(".feed-title").scrollIntoView({block:"start"});
}
function chips(){
  $("prediction-hint").hidden=!state.predicted;
  const parts=[];
  for(const key of ["q","phase","vote","bucket","sentiment","stance","predicted"]){
    const value=state[key]; if(!value) continue;
    const label={q:"Search",phase:"Phase",vote:"Vote",bucket:"Playtime",sentiment:"VADER",stance:"Human annotation",predicted:"Model estimate"}[key];
    parts.push(label+" · "+(key==="stance" && value==="unlabeled"?"No human label":key==="stance" && value==="annotated"?"All annotated reviews":key==="vote"?voteName(value):human(value)));
  }
  if(state.start) parts.push(date(state.start,true)+" – "+date(state.end,true)+" UTC (end exclusive)");
  $("active").innerHTML=parts.length ? parts.map(p=>'<span class="chip">'+esc(p)+'</span>').join("")+
    '<button class="clear" data-clear>Clear all</button>' : "";
}
function card(r,raw){
  const yes=r.voted_up, text=r.review || "(Empty review)", t=raw ? r.timestamp_created*1000 : r.created_utc;
  const hours=raw ? r.author_playtime_at_review/60 : r.playtime_at_review_hrs;
  const laterEdit = !raw && state.end && r.timestamp_updated*1000 >= Date.parse(state.end);
  const editNote = laterEdit ? '<span class="edit-note">Edited after this interval · '+
    date(r.timestamp_updated*1000,true)+' UTC</span>' : "";
  const prediction = !raw && r.predicted_stance ? '<p class="card-stances">Model estimate · '+
    esc(human(r.predicted_stance))+'<span>Human label · '+(r.gold_label?esc(human(r.gold_label)):"Unlabeled")+'</span></p>' : "";
  const who=raw ? "Review "+r.recommendationid : "Reviewer "+r.author_id_hash.slice(0,8);
  return '<article class="card"><div class="card-head"><div class="vote-icon '+(yes?"":"down")+'">'+icon(yes?"up":"down")+
    '</div><div><div class="verdict">'+voteName(yes?"yes":"no")+'</div><div class="card-meta">'+date(t,true)+' UTC · '+
    Number(hours).toFixed(1)+' hrs at review</div>'+editNote+'</div><div class="who">'+icon("user")+esc(who)+'</div></div>'+
    '<p class="review-text">'+esc(text)+'</p>'+prediction+'<div class="actions"><span>'+icon("up")+fmt(r.votes_up)+' helpful</span><span>'+
    icon("smile")+fmt(r.votes_funny)+' funny</span></div><details '+(raw ? "" : 'data-id="'+esc(r.recommendationid)+'"')+
    '><summary>'+(raw?"Raw metadata":"Review details")+'</summary><div>'+(raw?dl(Object.entries(r)):"")+'</div></details></article>';
}
async function loadDetail(el){
  if(!el.open || el.dataset.loaded) return;
  el.dataset.loaded="true";
  const box=el.querySelector("div"); box.textContent="Loading…";
  try{
    const r=await api("review",{id:el.dataset.id});
    const main=[["Review ID",r.recommendationid],["Phase",r.phase],["Cleaned text",r.text_clean],
      ["VADER sentiment",r.vader_label],["VADER compound",r.vader_compound]];
    if(r.predicted_stance) main.push(["Predicted stance (model estimate)",human(r.predicted_stance)]);
    if(r.gold_label) main.push(["Verified stance (gold label)",r.gold_label],["Annotation source",r.label_source]);
    if(r.suggested_label) main.push(["Candidate suggestion",r.suggested_label]);
    const omit=new Set(["recommendationid","phase","text_clean","review","vader_label","vader_compound","predicted_stance","gold_label","label_source","suggested_label"]);
    box.innerHTML=dl(main)+'<details><summary>All metadata</summary>'+dl(Object.entries(r).filter(([k])=>!omit.has(k)))+'</details>';
  }catch(e){delete el.dataset.loaded; box.textContent=e.message;}
}
function pager(data,raw){
  const box=$(raw?"raw-pager":"pager");
  if(!data.total){box.replaceChildren();return;}
  box.innerHTML='<div class="pager"><button data-step="-1" '+(data.page===1?"disabled":"")+'>Previous</button><label>Page '+
    '<input aria-label="Page number" type="number" min="1" max="'+data.pages+'" value="'+data.page+'"></label> of '+fmt(data.pages)+
    '<button data-step="1" '+(data.page===data.pages?"disabled":"")+'>Next</button></div>';
  const go=n=>{
    if(!Number.isInteger(n)||n<1||n>data.pages){box.querySelector("input").value=data.page;return;}
    if(raw) rawPage=n; else state.page=n;
    refresh().catch(fail);
    (raw?$("raw"):document.querySelector(".feed-title")).scrollIntoView();
  };
  box.querySelectorAll("button").forEach(b=>b.onclick=()=>go(data.page+Number(b.dataset.step)));
  box.querySelector("input").onchange=e=>go(Number(e.target.value));
}
async function refresh(){
  const seq=++request, raw=view==="raw";
  if(view==="analysis") return;
  if(!raw) chips();
  const data=await api("reviews",raw?{view:"raw",page:rawPage}:state);
  if(seq!==request)return;
  const feed=$(raw?"raw-feed":"feed");
  if(!raw){$("match").textContent=fmt(data.total);$("match").setAttribute("aria-label",fmt(data.total)+" matching reviews");}
  feed.innerHTML=data.total ? data.items.map(r=>card(r,raw)).join("") :
    '<p class="empty">No reviews match these filters. <button class="clear" data-clear>Clear all</button></p>';
  feed.querySelectorAll("[data-id]").forEach(d=>d.ontoggle=()=>loadDetail(d));
  pager(data,raw);
}
function utcMs(value){
  if(typeof value==="number")return value;
  const s=String(value).replace(" ","T");
  return Date.parse(s.length===10?s+"T00:00:00Z":/[Zz]|[+-]\d\d:\d\d$/.test(s)?s:s+"Z");
}
async function drawChart(){
  const bins=meta[mode], step=mode==="daily"?86400000:21600000;
  const mid=bins.map(b=>new Date(Date.parse(b.start)+step/2).toISOString());
  const trace=(key,color,axis)=>({type:"bar",name:voteName(key),x:mid,y:bins.map(b=>b[key]),yaxis:axis,
    customdata:bins.map(b=>[b.start,date(b.start,mode==="event")]),width:step*.78,marker:{color},
    hovertemplate:"%{customdata[1]} UTC<br>%{y:,} "+voteName(key)+"<extra></extra>"});
  const base={fixedrange:true,gridcolor:"#304151",zerolinecolor:"#4c6172",nticks:3,tickfont:{size:10},rangemode:"tozero"};
  const peak=meta.results.peak, narrow=window.innerWidth<650;
  const layout={autosize:true,height:$("chart").clientHeight,margin:{l:39,r:16,t:mode==="event"?36:20,b:27},
    paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",font:{family:"Segoe UI, Arial",color:"#aebfcc"},
    showlegend:false,hovermode:"closest",dragmode:"select",selectdirection:"h",clickmode:"event",
    xaxis:{type:"date",anchor:"free",position:0,showgrid:false,range:[bins[0].start,new Date(Date.parse(bins.at(-1).start)+step).toISOString()],
      nticks:narrow?4:9,tickformat:"%d %b",tickfont:{size:11},fixedrange:false},
    yaxis:{...base,domain:[.37,1]},yaxis2:{...base,domain:[0,.36],autorange:"reversed"},
    shapes:[{type:"line",x0:peak,x1:peak,y0:0,y1:1,xref:"x",yref:"paper",line:{color:"#eeb39c",width:1,dash:"dot"}}],
    annotations:mode==="event"?[]:[{x:peak,xref:"x",y:1,yref:"paper",yanchor:"bottom",xanchor:mode==="daily"?"right":"left",
      text:"FAQ backlash",showarrow:false,font:{size:11,color:"#f0b8a6"},bgcolor:"#20303e",borderpad:2}]};
  const el=$("chart");
  await Plotly.react(el,[trace("yes","#66c0f4","y"),trace("no","#ed937e","y2")],layout,
    {responsive:true,displayModeBar:false,displaylogo:false,doubleClick:false});
  chartReady=true;
  const note=$("peak-note");
  note.hidden=mode!=="event";
  if (!note.hidden) {
    const {start,negative,total}=meta.peak_case;
    const fraction=(Date.parse(start)-Date.parse(bins[0].start))/(step*bins.length);
    note.style.setProperty("--peak-x","calc("+fraction*100+"% + "+(39-55*fraction)+"px)");
    const day=new Intl.DateTimeFormat("en-US",{month:"short",day:"numeric",timeZone:"UTC"}).format(new Date(start));
    note.textContent=day+" peak · "+fmt(negative)+" of "+fmt(total)+" reviews were negative";
  }
  el.removeAllListeners("plotly_click"); el.removeAllListeners("plotly_selected");
  el.on("plotly_click",e=>{
    const p=e.points?.[0];if(!p)return;
    const start=p.customdata[0];choose({start,end:new Date(Date.parse(start)+step).toISOString(),vote:p.curveNumber===0?"yes":"no"});
  });
  el.on("plotly_selected",e=>{
    if(!e?.range?.x)return;
    const bounds=e.range.x.map(utcMs).sort((a,b)=>a-b);
    const selected=bins.filter(b=>Date.parse(b.start)<bounds[1] && Date.parse(b.start)+step>bounds[0]);
    if(selected.length) choose({start:selected[0].start,end:new Date(Date.parse(selected.at(-1).start)+step).toISOString()});
  });
  document.querySelectorAll("[data-mode]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.mode===mode));
}
function table(headers,rows){
  return '<div class="scroll"><table><thead><tr>'+headers.map(x=>'<th>'+esc(x)+'</th>').join("")+
    '</tr></thead><tbody>'+rows.map(c=>'<tr>'+c.map(x=>'<td>'+x+'</td>').join("")+'</tr>').join("")+'</tbody></table></div>';
}
function panel(title,help,body){
  return '<section class="analysis-panel"><h3>'+title+'</h3><p class="hint">'+help+'</p>'+body+'</section>';
}
function analysis(){
  const s=meta.results;
  const chart=(id,label)=>'<div class="analysis-chart" id="'+id+'" role="figure" aria-label="'+esc(label)+'"></div>';
  const phaseRows=meta.phases.map(r=>['<button class="drill" data-phase="'+esc(r.phase)+'">'+esc(phaseName(r.phase))+'</button>',
    fmt(r.size),fmt(r.negative),'<span class="bar-cell"><i style="width:'+Math.min(85,250*r.negative/r.size)+'px"></i>'+
    pct(r.negative,r.size)+'</span>']);
  const sentiments=["positive","neutral","negative"];
  const matrixRows=["yes","no"].map(v=>[voteName(v),...sentiments.map(sent=>{
    const n=meta.matrix.find(r=>r.voted_up===(v==="yes")&&r.vader_label===sent)?.count??0;
    const label=voteName(v)+" + "+sent+" sentiment";
    return '<button class="drill" data-cross="'+v+' '+sent+'" aria-label="'+label+', '+fmt(n)+' reviews">'+fmt(n)+'</button>';
  })]);
  const shockNames = {
    Baseline_NegRate_PreT1: "Baseline negative rate", Peak_NegRate: "Peak negative rate",
    Shock_Magnitude_DeltaNegRate: "Increase from baseline", Excess_Negative_Reviews: "Excess negative reviews",
    Onset_Velocity_From_T1_Hrs: "Time from IGF trigger", Onset_Velocity_From_T2_Hrs: "Time from FAQ",
    Decay_Lambda_Per_Hr: "Decay rate per hour", Recovery_Half_Life_Hrs: "Recovery half-life"
  };
  const shockRows=s.shock.map(r=>{
    let value=String(r.value);
    if(r.metric.startsWith("Shock_")) value=(100*r.value).toFixed(2)+" percentage points";
    else if(r.metric.includes("NegRate")) value=(100*r.value).toFixed(2)+"%";
    else if(r.metric.endsWith("_Hrs")) value=r.value+" h";
    return [esc(shockNames[r.metric] ?? human(r.metric)),esc(value),esc(r.detail)];
  });
  const modelKeys=Object.keys(s.models[0]);
  $("analysis").innerHTML='<div class="section-title"><h2>Project analysis</h2></div>'+
    panel("Review phases","Select a phase to read its reviews. P1 is descriptive because of its small sample.",
      '<div class="analysis-split">'+chart("phase-chart","Negative recommendation rate by phase")+
      table(["Phase","Cleaned reviews","Not recommended","Negative rate"],phaseRows)+'</div>')+
    panel("Recommendation × VADER sentiment","Select a count to read reviews with that exact Steam vote and sentiment.",
      table(["Steam vote","Positive sentiment","Neutral sentiment","Negative sentiment"],matrixRows))+
    '<div class="section-title"><h2>Full-snapshot notebook results</h2></div><p class="hint">Saved outputs from the executed notebook · '+
    fmt(meta.clean)+' cleaned reviews. Feed filters apply only to the review browser.</p>'+
    panel("Shock and recovery","Negative recommendation rate per six-hour UTC bin. The dotted line marks the pre-event baseline. Select a point to read its negative reviews.",
      chart("shock-chart","Six-hour negative recommendation rate during the November event")+
      '<p class="hint">Verified stance labels cover '+fmt(meta.peak_case.verified)+' of the '+fmt(meta.peak_case.negative)+
      ' negative reviews in the peak interval. '+Object.entries(meta.peak_case.stances).map(([label,count])=>
        fmt(count)+' '+esc(human(label))).join(' · ')+'. <a class="worksheet" href="/api/peak-worksheet.csv" download>Download peak annotations</a></p>'+
      '<details><summary>Shock and recovery metrics</summary>'+table(["Notebook metric","Value","Notebook detail"],shockRows)+'</details>')+
    panel("Predicted stance totals","Full-snapshot model estimates from the executed notebook.",
      '<div class="analysis-split">'+chart("stance-chart","Predicted share of the cleaned corpus by stance")+
      table(["Predicted stance","Reviews","Share"],Object.entries(s.stance).map(([k,v])=>[
        esc(human(k)),
        fmt(v),pct(v,meta.clean)]))+'</div>')+
    panel("Held-out model comparison",fmt(s.train)+" training reviews · "+fmt(s.test)+" held-out reviews · "+s.folds+" inner folds.",
      chart("model-chart","Held-out macro F1 for text-only and multimodal classifiers")+
      '<details><summary>All held-out scores</summary>'+table(modelKeys.map(human),s.models.map(r=>modelKeys.map(k=>typeof r[k]==="number"?r[k].toFixed(4):esc(human(r[k])))))+"</details>");
}
async function init(){
  meta=await api("summary");
  document.querySelectorAll("[data-icon]").forEach(e=>e.innerHTML=icon(e.dataset.icon));
  const m=meta.manifest;
  $("peak-note").onclick=()=>{
    const {start,end}=meta.peak_case;
    Plotly.relayout($("chart"),{selections:[]}).catch(fail);
    drill({start,end,vote:"no"});
  };
  $("num-clean").textContent=fmt(meta.clean); $("pct-yes").textContent=pct(meta.yes,meta.clean);
  $("ratio-fill").style.width=pct(meta.yes,meta.clean);
  $("stamp").textContent="Snapshot "+date(m.scrape_utc)+" · "+m.params.language.replace(/^./,c=>c.toUpperCase());
  $("raw-counts").textContent=fmt(meta.raw)+" raw reviews · "+fmt(meta.clean)+" cleaned reviews · "+fmt(meta.excluded)+" excluded. Showing raw records absent from the cleaned corpus.";
  $("collection").innerHTML=dl([["Steam App ID",m.app_id],["Collected (UTC)",date(m.scrape_utc,true)],
    ["Review window (UTC)",date(m.utc_date_min,true)+" – "+date(m.utc_date_max,true)],["Pages fetched",m.pages_fetched],
    ...Object.entries(m.params).filter(([k])=>k!=="appid")]);
  options("phase",[["","All phases"],...meta.phases.map(r=>[r.phase,phaseName(r.phase)])]);
  options("vote",[["","All votes"],["yes","Recommended"],["no","Not Recommended"]]);
  options("bucket",[["","All playtimes"],...meta.buckets.map(v=>[v,human(v)])]);
  const counts = Object.entries(meta.gold_counts);
  const annotated = counts.reduce((total,[,n])=>total+n,0);
  $("coverage").textContent = fmt(annotated)+" annotated";
  const predicted=Object.entries(meta.predicted_counts);
  options("predicted",predicted.length ? [["","All predictions"],...predicted.map(([k,n])=>[k,human(k)+" ("+fmt(n)+")"])]
    : [["","Unavailable for this snapshot"]]);
  $("predicted").disabled=!predicted.length;
  options("stance",[["","All reviews"],["unlabeled","No human label ("+fmt(meta.clean-annotated)+")"],["annotated","All annotated ("+fmt(annotated)+")"],
    ...counts.map(([k,n])=>[k,human(k)+" ("+fmt(n)+")"])]);
  options("sentiment",[["","All sentiments"],...["positive","neutral","negative"].map(v=>[v,v[0].toUpperCase()+v.slice(1)])]);
  for(const id of ["phase","vote","bucket","sentiment","stance","predicted","sort"]) $(id).onchange=e=>choose({[id]:e.target.value,q:$("q").value});
  $("q").oninput=e=>{clearTimeout(searchTimer);const q=e.target.value;searchTimer=setTimeout(()=>choose({q}),120);};
  $("filter-toggle").setAttribute("aria-expanded","false");
  $("filter-toggle").onclick=e=>e.currentTarget.setAttribute("aria-expanded",$("filters").classList.toggle("open"));
  document.addEventListener("click",e=>{
    const b=e.target.closest("button");if(!b)return;
    if(b.hasAttribute("data-clear")) {
      choose({},true);
      if(chartReady) Plotly.relayout($("chart"),{selections:[]});
    }
    if(b.dataset.view)changeView(b.dataset.view);
    if(b.dataset.phase)drill({phase:b.dataset.phase});
    if(b.dataset.cross){const [vote,sentiment]=b.dataset.cross.split(" ");drill({vote,sentiment});}
    if(b.dataset.mode && b.dataset.mode!==mode){
      mode=b.dataset.mode; choose({start:"",end:""});drawChart().catch(fail);
    }
  });
  const img=document.querySelector(".art img");img.onerror=()=>img.hidden=true;
  if(img.complete&&!img.naturalWidth)img.hidden=true;
  matchMedia("(max-width:650px)").addEventListener("change",()=>drawChart().catch(fail));
  analysis();await Promise.all([drawChart(),refresh()]);
}
init().catch(fail);

