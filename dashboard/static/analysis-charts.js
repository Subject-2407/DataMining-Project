"use strict";

async function drawAnalysisCharts() {
  const panel = document.getElementById("analysis");
  const plots = [...panel.querySelectorAll(".analysis-chart")];
  if (plots.every(plot => plot.data)) {
    await Promise.all(plots.map(plot => Plotly.Plots.resize(plot)));
    return;
  }
  const blue = "#66c0f4", coral = "#ed937e", mint = "#80c8b0";
  const axis = {fixedrange:true, automargin:true, gridcolor:"#344455", zeroline:false};
  async function draw(id, traces, layout, open) {
    const plot = document.getElementById(id);
    await Plotly.react(plot, traces, {
      autosize:true, height:plot.clientHeight,
      margin:{l:48,r:28,t:27,b:44}, paper_bgcolor:"transparent", plot_bgcolor:"transparent",
      font:{family:"Segoe UI, Arial, sans-serif",color:"#c5d3df",size:12},
      hoverlabel:{bgcolor:"#243847",font:{color:"#fff"}}, showlegend:false, dragmode:false,
      ...layout,
    }, {displayModeBar:false,responsive:true});
    plot.removeAllListeners("plotly_click");
    if (open) plot.on("plotly_click", event => {
      const point = event.points?.[0];
      if (point) open(point);
    });
  }

  const phases = meta.phases;
  const phaseBars = {
    type:"bar", x:phases.map(r=>r.phase.split("_")[0]), y:phases.map(r=>100*r.negative/r.size),
    text:phases.map(r=>pct(r.negative,r.size)), textposition:"outside", cliponaxis:false,
    marker:{color:coral}, customdata:phases.map(r=>[r.phase,r.negative,r.size]),
    hovertemplate:"%{customdata[0]}<br>%{customdata[1]:,} of %{customdata[2]:,} negative<extra></extra>",
  };
  const bins = meta.event;
  const baseline = meta.results.shock.find(r=>r.metric==="Baseline_NegRate_PreT1").value*100;
  const eventLine = {
    type:"scatter",mode:"lines+markers",x:bins.map(b=>b.start),
    y:bins.map(b=>b.yes+b.no ? 100*b.no/(b.yes+b.no) : null),
    customdata:bins.map(b=>[b.start,b.no,b.no+b.yes]), line:{color:coral,width:2.5},
    marker:{size:6,color:coral},fill:"tozeroy",fillcolor:"rgba(237,147,126,.12)",
    hovertemplate:"%{x|%d %b %H:%M} UTC<br>%{y:.2f}% negative<br>%{customdata[1]} of %{customdata[2]} reviews<extra></extra>",
  };
  const stances = Object.entries(meta.results.stance);
  const stanceRing = {
    type:"pie",hole:.63,sort:false,direction:"clockwise",labels:stances.map(([k])=>human(k)),
    values:stances.map(([,v])=>v),customdata:stances.map(([k])=>k),textinfo:"percent",
    textposition:"inside",textfont:{size:13,color:"#11212c"},
    marker:{colors:[blue,mint,coral],line:{color:"#182431",width:2}},
    hovertemplate:"%{label}<br>%{value:,} reviews · %{percent}<extra></extra>",
  };
  const rows = meta.results.models;
  const models = [...new Set(rows.map(r=>r.Model))];
  const shortName = {LogisticRegression:"Logistic regression",MultinomialNB:"Naive Bayes",SVM:"SVM"};
  const comparisons = ["Text_Only","Multimodal"].map((regime,index)=>{
    const scores = models.map(m=>rows.find(r=>r.Model===m && r.Regime===regime).Macro_F1);
    return {type:"bar",orientation:"h",name:human(regime),x:scores,y:models.map(m=>shortName[m] || m),
      marker:{color:index?blue:mint},text:scores.map(n=>n.toFixed(4)),textposition:"inside",
      insidetextanchor:"end",textfont:{color:"#132331"},hovertemplate:"%{y}<br>Macro F1 %{x:.4f}<extra>%{fullData.name}</extra>"};
  });
  await Promise.all([
    draw("phase-chart",[phaseBars],{
      yaxis:{...axis,ticksuffix:"%",rangemode:"tozero"},xaxis:{...axis,showgrid:false},bargap:.42,
    },p=>drill({phase:p.customdata[0]})),
    draw("shock-chart",[eventLine],{
      xaxis:{...axis,type:"date",tickformat:"%d %b",nticks:6},yaxis:{...axis,range:[0,100],ticksuffix:"%"},
      shapes:[{type:"line",xref:"paper",x0:0,x1:1,y0:baseline,y1:baseline,line:{color:blue,dash:"dot",width:2}}],
    },p=>{
      const start=p.customdata[0];
      drill({vote:"no",start,end:new Date(Date.parse(start)+21600000).toISOString()});
    }),
    draw("stance-chart",[stanceRing],{
      margin:{l:16,r:16,t:12,b:12},
      annotations:[{text:"<b>"+fmt(meta.clean)+"</b><br>reviews",showarrow:false,x:.5,y:.5,font:{size:16}}],
    }),
    draw("model-chart",comparisons,{
      barmode:"group",bargap:.25,margin:{l:110,r:20,t:12,b:45},xaxis:{...axis,range:[0,1],title:{text:"Held-out macro F1"}},
      yaxis:{...axis,showgrid:false},showlegend:true,legend:{orientation:"h",x:0,y:1.17,itemclick:false,itemdoubleclick:false},
    }),
  ]);
}

