// app.js
const chartState = {
  pca: null,
  metric: null,
  distribution: null,
  metrics: null,
  status: null
};

async function fetchJson(path){
  const resp = await fetch(`/api/${path}`);
  if (!resp.ok) throw new Error(`${path} fetch failed`);
  return await resp.json();
}

function plotPCA(data){
  const ctx=document.getElementById('pcaChart').getContext('2d');
  const datasets=[];
  if (data.real) datasets.push({label:'Real', data:data.real.map(p=>({x:p[0], y:p[1]})), backgroundColor:'blue'});
  if (data.gan) datasets.push({label:'GAN', data:data.gan.map(p=>({x:p[0], y:p[1]})), backgroundColor:'red'});
  Object.keys(data).filter(k=>k.startsWith('private_e_')).forEach(k=>{
    datasets.push({label:k, data:data[k].map(p=>({x:p[0], y:p[1]})), backgroundColor:'#0f9d58'});
  });
  chartState.pca = new Chart(ctx,{
    type:'scatter',
    data:{datasets},
    options:{
      responsive:true,
      maintainAspectRatio:false,
      plugins:{legend:{position:'top'}},
      scales:{
        x:{grid:{color:'rgba(22, 39, 61, 0.08)'}},
        y:{grid:{color:'rgba(22, 39, 61, 0.08)'}}
      }
    }
  });
}

function datasetKeys(metrics) {
  const ordered = ['real', 'gan'];
  const privateKeys = Object.keys(metrics).filter(k=>k.startsWith('private_e_')).sort();
  return ordered.filter(k => metrics[k]).concat(privateKeys);
}

function readableLabel(key) {
  return key === 'real' ? 'Real' : key === 'gan' ? 'Synthetic' : key.replace('private_e_', 'Private ε=');
}

function plotMetric(metrics, metricKey='accuracy'){
  const ctx=document.getElementById('accuracyChart').getContext('2d');
  const keys = datasetKeys(metrics);
  const labels = keys.map(readableLabel);
  const values = keys.map(k => Number(metrics[k]?.[metricKey] ?? 0));
  const colors = keys.map((k, index) => {
    if (k === 'real') return '#0e7490';
    if (k === 'gan') return '#ef4444';
    return ['#0f9d58', '#84cc16', '#14b8a6', '#22c55e'][index % 4];
  });

  if (chartState.metric) {
    chartState.metric.destroy();
  }

  chartState.metric = new Chart(ctx,{
    type:'bar',
    data:{
      labels,
      datasets:[{
        label:metricKey.toUpperCase(),
        data:values,
        backgroundColor:colors,
        borderRadius:12
      }]
    },
    options:{
      responsive:true,
      maintainAspectRatio:false,
      plugins:{legend:{display:false}},
      scales:{
        y:{beginAtZero:true, max:1, grid:{color:'rgba(22, 39, 61, 0.08)'}},
        x:{grid:{display:false}}
      }
    }
  });
}

function plotDistribution(data){
  const ctx=document.getElementById('distChart').getContext('2d');
  const labels=data.real.bins.slice(0,-1);
  const datasets=[{label:'Real', data:data.real.counts, borderColor:'blue', backgroundColor:'rgba(54,162,235,0.4)', fill:true}];
  if (data.gan) datasets.push({label:'GAN', data:data.gan.counts, borderColor:'red', backgroundColor:'rgba(255,99,132,0.4)', fill:true});
  Object.keys(data).filter(k=>k.startsWith('private_e_')).forEach(k=>{
    datasets.push({label:k, data:data[k].counts, borderColor:'#0f9d58', backgroundColor:'rgba(15,157,88,0.16)', fill:true});
  });
  chartState.distribution = new Chart(ctx,{
    type:'line',
    data:{labels,datasets},
    options:{
      responsive:true,
      maintainAspectRatio:false,
      plugins:{legend:{position:'top'}},
      scales:{
        y:{type:'logarithmic', grid:{color:'rgba(22, 39, 61, 0.08)'}},
        x:{grid:{display:false}}
      }
    }
  });
}

function renderStatus(status) {
  const container = document.getElementById('statusSummary');
  const best = status.bestAccuracy
    ? `${readableLabel(status.bestAccuracy.name)} at ${(status.bestAccuracy.accuracy * 100).toFixed(1)}%`
    : 'No metrics available';

  container.innerHTML = `
    <article class="status-chip">
      <span class="chip-label">Artifacts</span>
      <strong>${status.availableArtifacts}</strong>
    </article>
    <article class="status-chip">
      <span class="chip-label">Private Variants</span>
      <strong>${status.privateVariants}</strong>
    </article>
    <article class="status-chip">
      <span class="chip-label">Generator</span>
      <strong>${status.generationMethod}</strong>
    </article>
    <article class="status-chip status-chip-wide">
      <span class="chip-label">Best Accuracy</span>
      <strong>${best}</strong>
    </article>
  `;
}

function buildInsights(metrics, status) {
  const keys = datasetKeys(metrics);
  const sorted = keys
    .map(name => ({ name, values: metrics[name] }))
    .filter(entry => entry.values)
    .sort((a, b) => (b.values.accuracy ?? 0) - (a.values.accuracy ?? 0));
  const privacyNotes = Object.entries(status.privacyMetrics || {}).map(([name, values]) => {
    const epsilon = name.replace('epsilon_', '');
    const diff = values.mean_absolute_difference?.toFixed(3) ?? 'n/a';
    return `ε=${epsilon} changed features by ${diff} on average`;
  });

  const insights = [
    sorted[0]
      ? `${readableLabel(sorted[0].name)} currently leads on accuracy at ${(sorted[0].values.accuracy * 100).toFixed(1)}%.`
      : 'No scored models available yet.',
    metrics.real
      ? `Real test accuracy is ${(metrics.real.accuracy * 100).toFixed(1)}% with F1 ${(metrics.real.f1 * 100).toFixed(1)}%.`
      : 'Real-data evaluation is missing.',
    privacyNotes[0] || 'Privacy metrics will appear after synthetic generation runs.',
    status.hasSyntheticLabels
      ? 'Synthetic and privacy variants now reuse inherited labels, so their dashboard metrics are comparable.'
      : 'Synthetic labels are missing, so synthetic metrics may be incomplete.'
  ];

  document.getElementById('insightGrid').innerHTML = insights
    .map(text => `<article class="insight-card"><p>${text}</p></article>`)
    .join('');
}

function wireControls() {
  const metricSelect = document.getElementById('metricSelect');
  metricSelect.addEventListener('change', event => {
    plotMetric(chartState.metrics, event.target.value);
  });
}

async function init(){
  try{
    const [pca, dist, metrics, status] = await Promise.all([fetchJson('pca'), fetchJson('distribution'), fetchJson('metrics'), fetchJson('status')]);
    chartState.metrics = metrics;
    chartState.status = status;
    renderStatus(status);
    plotPCA(pca);
    plotDistribution(dist);
    plotMetric(metrics);
    buildInsights(metrics, status);
    wireControls();
  } catch(e){ console.error(e); document.body.insertAdjacentHTML('beforeend', `<p style="color:red;">${e.message}</p>`); }
}

init();
