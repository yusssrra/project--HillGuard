/* ==========================================================================
   HILLGUARD-AI v2 — Interactive Dashboard Engine
   Works live with FastAPI backend AND standalone on Vercel via precomputed data
   ========================================================================== */

const POLICY_PRESETS = {
  balanced: { entropy: 0.72, disagreement: 0.16 },
  conservative: { entropy: 0.58, disagreement: 0.11 },
  sensitive: { entropy: 0.82, disagreement: 0.22 }
};

const state = {
  data: null,
  apiOnline: false,
  currentPreset: 'Cloudburst Flash Surge',
  currentBasin: 'BASIN_01',
  currentPolicy: 'balanced',
  activeConfig: null,
  autoCycleTimer: null,
  latestResult: null,
  charts: {},
  map: null,
  mapMode: 'leaflet',
  markers: {}
};

// ---------------- Helpers ----------------
const $ = (id) => document.getElementById(id);

function showToast(msg) {
  const el = $('toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.remove('show'), 2600);
}

function getRiskColor(risk) {
  const colors = state.data?.class_colors || {
    Low: '#10B981', Moderate: '#F59E0B', High: '#F97316', Severe: '#DC2626', Uncertain: '#8B5CF6'
  };
  return colors[risk] || '#64748b';
}

function severityClassName(risk, abstain) {
  if (abstain || risk === 'Uncertain') return 'severity-uncertain';
  return `severity-${(risk || 'low').toLowerCase()}`;
}

function getSliderConfig() {
  const p = POLICY_PRESETS[state.currentPolicy] || POLICY_PRESETS.balanced;
  return {
    ...state.activeConfig,
    entropy_limit: p.entropy,
    disagreement_limit: p.disagreement
  };
}

function renderPresetTelemetry() {
  const c = state.activeConfig;
  if (!c) return;
  const p = POLICY_PRESETS[state.currentPolicy] || POLICY_PRESETS.balanced;
  $('entropyLimitVal').textContent = p.entropy.toFixed(2);
  $('disagreementLimitVal').textContent = p.disagreement.toFixed(2);

  $('presetTelemetryGrid').innerHTML = `
    <div class="telemetry-tile"><span>Rain (1h)</span><strong>${c.rain_now.toFixed(1)} mm/h</strong></div>
    <div class="telemetry-tile"><span>Prior 6h Rain</span><strong>${c.previous.toFixed(1)} mm/h</strong></div>
    <div class="telemetry-tile"><span>Soil Sat.</span><strong>${Math.round(c.soil_moisture * 100)}%</strong></div>
    <div class="telemetry-tile"><span>River Stage</span><strong>${c.river_stage_m.toFixed(1)} m</strong></div>
    <div class="telemetry-tile"><span>Slope</span><strong>${c.slope_deg.toFixed(1)}°</strong></div>
    <div class="telemetry-tile"><span>Elevation</span><strong>${Math.round(c.elevation_m)} m</strong></div>
    <div class="telemetry-tile"><span>Drainage</span><strong>${c.drainage_density.toFixed(1)} km/km²</strong></div>
    <div class="telemetry-tile"><span>Temp / RH</span><strong>${c.temperature_c.toFixed(0)}°C · ${Math.round(c.humidity_pct)}%</strong></div>
  `;
}

// ---------------- Client-Side Fallback Physics Engine (for Vercel Static Mode) ----------------
function simulateLocally(cfg) {
  // Check if sliders closely match a precomputed preset
  for (const [name, scen] of Object.entries(state.data.scenarios)) {
    const c = scen.config;
    const match =
      Math.abs(c.rain_now - cfg.rain_now) < 0.01 &&
      Math.abs(c.previous - cfg.previous) < 0.01 &&
      Math.abs(c.soil - cfg.soil_moisture) < 0.005 &&
      Math.abs(c.river - cfg.river_stage_m) < 0.05;
    if (match) {
      const probs = scen.probs;
      const ent = scen.entropy;
      const dis = scen.disagreement;
      return finalizeDecision(cfg, probs, ent, dis, scen.xai, scen.model_breakdown, scen.hydrograph);
    }
  }

  // Otherwise run causal hydrological approximation matching HILLGUARD-AI's feature logic
  const hydro = [];
  let api = 0;
  for (let h = 0; h < 24; h++) {
    const r = h === 23 ? cfg.rain_now : cfg.previous;
    api = 0.85 * api + r;
    hydro.push({ hour: h, rainfall: Number(r.toFixed(2)), api: Number(api.toFixed(3)) });
  }

  const rain3h = cfg.rain_now + 2 * cfg.previous;
  const rain6h = cfg.rain_now + 5 * cfg.previous;
  const terrain = 0.55 * (cfg.slope_deg / 60) + 0.45 * (cfg.drainage_density / 6);
  const burst = cfg.rain_now / Math.max(cfg.previous, 1.0);

  // Composite hazard score
  const score =
    0.032 * cfg.rain_now +
    0.014 * api +
    1.85 * cfg.soil_moisture +
    0.52 * cfg.river_stage_m +
    1.1 * terrain +
    0.08 * Math.min(burst, 10) -
    2.65;

  // Softmax over 4 class centers
  const centers = [-1.4, 0.2, 1.55, 2.9];
  const logits = centers.map((mu) => -Math.pow(score - mu, 2) / 1.35);
  const maxLogit = Math.max(...logits);
  const exps = logits.map((l) => Math.exp(l - maxLogit));
  const sumExp = exps.reduce((a, b) => a + b, 0);
  const probs = exps.map((e) => Number((e / sumExp).toFixed(4)));

  // Shannon entropy (normalized)
  const rawEnt = -probs.reduce((acc, p) => acc + (p > 1e-9 ? p * Math.log(p) : 0), 0);
  const ent = Number(Math.min(1, rawEnt / Math.log(4)).toFixed(4));

  // Synthetic inter-model votes around consensus
  const conflictBoost = (cfg.rain_now > 30 && cfg.soil_moisture < 0.35 && cfg.temperature_c < 2) ? 0.14 : 0.025;
  const jitter = (shift) => {
    const arr = probs.map((p, i) => Math.max(0.001, p + shift * (i - 1.5)));
    const s = arr.reduce((a, b) => a + b, 0);
    return arr.map((v) => Number((v / s).toFixed(4)));
  };
  const breakdown = {
    random_forest: jitter(-conflictBoost),
    extra_trees: jitter(conflictBoost * 0.6),
    gradient_boosting: jitter(conflictBoost * 0.9)
  };
  const dis = Number((conflictBoost * 1.15).toFixed(4));

  // Feature attributions relative to safe baseline
  const rawAttrs = [
    { name: 'Antecedent Precip Index (API)', actual: api.toFixed(1), base: '5.0', value: Number(Math.max(-0.15, Math.min(0.6, (api - 5) / 260)).toFixed(4)) },
    { name: 'Latest 1h Rainfall (mm)', actual: cfg.rain_now.toFixed(1), base: '2.0', value: Number(((cfg.rain_now - 2) / 280).toFixed(4)) },
    { name: '6h Accumulated Rain (mm)', actual: rain6h.toFixed(1), base: '12.0', value: Number(((rain6h - 12) / 900).toFixed(4)) },
    { name: 'River Stage Level (m)', actual: cfg.river_stage_m.toFixed(2), base: '1.2', value: Number(((cfg.river_stage_m - 1.2) / 38).toFixed(4)) },
    { name: 'Soil Moisture Saturation', actual: cfg.soil_moisture.toFixed(2), base: '0.35', value: Number(((cfg.soil_moisture - 0.35) / 6).toFixed(4)) },
    { name: '3h Accumulated Rain (mm)', actual: rain3h.toFixed(1), base: '6.0', value: Number(((rain3h - 6) / 600).toFixed(4)) },
    { name: 'Terrain Runoff Susceptibility', actual: terrain.toFixed(2), base: '0.35', value: Number(((terrain - 0.35) / 8).toFixed(4)) },
    { name: 'Rain Burst Ratio (x baseline)', actual: burst.toFixed(1), base: '1.0', value: Number(((Math.min(burst, 15) - 1) / 140).toFixed(4)) },
    { name: 'Catchment Terrain Slope (°)', actual: cfg.slope_deg.toFixed(1), base: '25.0', value: Number(((cfg.slope_deg - 25) / 450).toFixed(4)) },
    { name: 'Relative Humidity (%)', actual: cfg.humidity_pct.toFixed(0), base: '65', value: Number(((cfg.humidity_pct - 65) / 950).toFixed(4)) }
  ].sort((a, b) => Math.abs(b.value) - Math.abs(a.value));

  const xai = {
    escalators: rawAttrs.filter((a) => a.value > 0).slice(0, 5).map((a) => ({
      display_name: a.name, actual_value: a.actual, baseline_value: a.base, contribution: a.value
    })),
    mitigators: rawAttrs.filter((a) => a.value < 0).slice(0, 5).map((a) => ({
      display_name: a.name, actual_value: a.actual, baseline_value: a.base, contribution: a.value
    })),
    attributions: rawAttrs.map((a) => ({ name: a.name, value: a.value }))
  };

  return finalizeDecision(cfg, probs, ent, dis, xai, breakdown, hydro);
}

function finalizeDecision(cfg, probs, entropy, disagreement, xai, breakdown, hydrograph) {
  const classes = state.data.class_names;
  let bestIdx = 0;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[bestIdx]) bestIdx = i;
  }
  const confidence = probs[bestIdx];
  const abstain = entropy > cfg.entropy_limit || disagreement > cfg.disagreement_limit;
  const risk = abstain ? 'Uncertain' : classes[bestIdx];
  const basinMeta = state.data.basins[cfg.catchment_id] || { name: cfg.catchment_id };
  const sev = state.data.severity_levels[risk] || state.data.severity_levels.Low;

  let status, message;
  if (abstain) {
    status = 'UNCERTAIN — HUMAN REVIEW REQUIRED';
    message = `Model uncertainty exceeded thresholds (Entropy ${entropy.toFixed(3)} / Disagreement ${disagreement.toFixed(3)}) for ${basinMeta.name}. Verify field gauges before public dispatch.`;
  } else if (risk === 'Severe') {
    status = 'SEVERE FLASH-FLOOD RISK';
    message = `CRITICAL: Extreme runoff surge predicted for ${basinMeta.name}. Immediate civil safety and evacuation protocols should be engaged.`;
  } else if (risk === 'High') {
    status = 'HIGH FLASH-FLOOD WARNING';
    message = `WARNING: Rapid catchment response expected in ${basinMeta.name}. Alert local response teams and monitor low-lying floodways.`;
  } else if (risk === 'Moderate') {
    status = 'MODERATE HYDROLOGICAL WATCH';
    message = `WATCH: Elevated soil saturation and rainfall buildup in ${basinMeta.name}. Maintain heightened gauge surveillance.`;
  } else {
    status = 'LOW MODELLED RISK';
    message = `Current hydrological parameters remain below alert thresholds in ${basinMeta.name}. Standard background monitoring active.`;
  }

  return {
    config: cfg,
    probs,
    entropy,
    disagreement,
    decision: {
      risk,
      status,
      message,
      confidence,
      abstain,
      color: getRiskColor(risk),
      action_directive: sev.action
    },
    xai,
    model_breakdown: breakdown,
    hydrograph
  };
}

// ---------------- Live FastAPI Integration ----------------
async function evaluateCurrentConfig() {
  const cfg = getSliderConfig();

  if (state.apiOnline) {
    try {
      const resp = await fetch('/simulate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(cfg)
      });
      if (resp.ok) {
        const res = await resp.json();
        const classes = state.data.class_names;
        const probs = classes.map((c) => Number((res.probabilities?.[c] ?? 0).toFixed(4)));
        const hydro = [];
        let api = 0;
        for (let h = 0; h < 24; h++) {
          const r = h === 23 ? cfg.rain_now : cfg.previous;
          api = 0.85 * api + r;
          hydro.push({ hour: h, rainfall: Number(r.toFixed(2)), api: Number(api.toFixed(3)) });
        }

        const xaiRaw = res.xai_explanation || {};
        const xai = {
          escalators: (xaiRaw.top_escalators || []).slice(0, 5),
          mitigators: (xaiRaw.top_mitigators || []).slice(0, 5),
          attributions: (xaiRaw.all_attributions || []).slice(0, 10).map((a) => ({
            name: a.display_name,
            value: Number(a.contribution)
          }))
        };

        const bd = {};
        if (res.model_breakdown) {
          for (const [m, dict] of Object.entries(res.model_breakdown)) {
            bd[m] = classes.map((c) => Number((dict[c] ?? 0).toFixed(4)));
          }
        }

        state.latestResult = {
          config: cfg,
          probs,
          entropy: Number(res.entropy),
          disagreement: Number(res.disagreement),
          decision: {
            risk: res.abstain ? 'Uncertain' : res.risk,
            status: res.status,
            message: res.message,
            confidence: Number(res.confidence),
            abstain: Boolean(res.abstain),
            color: getRiskColor(res.abstain ? 'Uncertain' : res.risk),
            action_directive: res.action_directive || ''
          },
          xai,
          model_breakdown: bd,
          hydrograph: hydro
        };
        renderAllDynamicViews();
        return;
      }
    } catch (err) {
      console.warn('Falling back to client-side engine:', err);
    }
  }

  state.latestResult = simulateLocally(cfg);
  renderAllDynamicViews();
}

// ---------------- Rendering ----------------
function renderAllDynamicViews() {
  const res = state.latestResult;
  if (!res) return;

  const { decision, config, entropy, disagreement } = res;
  const basin = state.data.basins[config.catchment_id] || { name: config.catchment_id, region: '' };

  // Hero Banner
  const banner = $('alertBanner');
  banner.className = `alert-banner ${severityClassName(decision.risk, decision.abstain)}`;
  $('alertBasinLabel').textContent = `${config.catchment_id} · ${basin.name}`;
  $('alertStatus').textContent = decision.status;
  $('alertMessage').textContent = decision.message;
  $('alertDirective').textContent = `Directive: ${decision.action_directive}`;
  $('heroConfidence').textContent = `${(decision.confidence * 100).toFixed(1)}%`;

  // KPIs
  $('kpiRisk').textContent = decision.risk;
  $('kpiRisk').style.color = decision.color;
  $('kpiRiskSub').textContent = decision.abstain ? 'Abstained (Human Verification)' : 'Consensus Ensemble Output';

  $('kpiRain').textContent = `${config.rain_now.toFixed(1)} mm/h`;
  const delta = config.rain_now - config.previous;
  $('kpiRainDelta').textContent = `${delta >= 0 ? '+' : ''}${delta.toFixed(1)} mm/h vs prior 6h`;

  $('kpiEntropy').textContent = entropy.toFixed(3);
  $('kpiDisagreement').textContent = disagreement.toFixed(3);

  renderHydroChart(res.hydrograph);
  renderProbChart(res.probs);
  renderModelVotesChart(res.model_breakdown);
  renderXai(res.xai);
  renderBulletin(res);
  renderSelectedBasinCard(config.catchment_id);
  syncActiveBasinOnMap(res);
}

function chartGridOptions() {
  return {
    color: 'rgba(148, 163, 184, 0.12)',
    borderColor: 'rgba(148, 163, 184, 0.2)'
  };
}

function renderHydroChart(hydro) {
  const ctx = $('hydroChart');
  if (state.charts.hydro) state.charts.hydro.destroy();

  state.charts.hydro = new Chart(ctx, {
    data: {
      labels: hydro.map((p) => `T-${23 - p.hour}h`),
      datasets: [
        {
          type: 'bar',
          label: 'Rainfall (mm/h)',
          data: hydro.map((p) => p.rainfall),
          backgroundColor: 'rgba(56, 189, 248, 0.72)',
          borderRadius: 5,
          yAxisID: 'y'
        },
        {
          type: 'line',
          label: 'Antecedent Precip Index (API)',
          data: hydro.map((p) => p.api),
          borderColor: '#10b981',
          backgroundColor: 'rgba(16, 185, 129, 0.14)',
          borderWidth: 2.5,
          tension: 0.35,
          pointRadius: 2,
          fill: true,
          yAxisID: 'y1'
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { labels: { color: '#cbd5e1', font: { size: 12 } } }
      },
      scales: {
        x: { ticks: { color: '#94a3b8', maxTicksLimit: 12 }, grid: { display: false } },
        y: {
          position: 'left',
          title: { display: true, text: 'Rainfall (mm/h)', color: '#7dd3fc' },
          ticks: { color: '#94a3b8' },
          grid: chartGridOptions()
        },
        y1: {
          position: 'right',
          title: { display: true, text: 'API Index', color: '#6ee7b7' },
          ticks: { color: '#94a3b8' },
          grid: { drawOnChartArea: false }
        }
      }
    }
  });
}

function renderProbChart(probs) {
  const ctx = $('probChart');
  if (state.charts.prob) state.charts.prob.destroy();

  const classes = state.data.class_names;
  const bg = classes.map((c) => getRiskColor(c));

  state.charts.prob = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: classes,
      datasets: [{
        label: 'Consensus Probability',
        data: probs.map((p) => Number((p * 100).toFixed(1))),
        backgroundColor: bg,
        borderRadius: 8
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: (ctx) => `${ctx.parsed.y}%` } }
      },
      scales: {
        x: { ticks: { color: '#e2e8f0' }, grid: { display: false } },
        y: {
          min: 0, max: 100,
          ticks: { color: '#94a3b8', callback: (v) => `${v}%` },
          grid: chartGridOptions()
        }
      }
    }
  });
}

function renderModelVotesChart(breakdown) {
  const ctx = $('modelVotesChart');
  if (state.charts.votes) state.charts.votes.destroy();

  const classes = state.data.class_names;
  const palette = ['#38bdf8', '#a78bfa', '#34d399'];
  const datasets = Object.entries(breakdown || {}).map(([name, arr], idx) => ({
    label: name.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase()),
    data: arr.map((v) => Number((v * 100).toFixed(1))),
    backgroundColor: palette[idx % palette.length],
    borderRadius: 6
  }));

  state.charts.votes = new Chart(ctx, {
    type: 'bar',
    data: { labels: classes, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: '#cbd5e1', font: { size: 11 } } } },
      scales: {
        x: { ticks: { color: '#e2e8f0' }, grid: { display: false } },
        y: {
          min: 0, max: 100,
          ticks: { color: '#94a3b8', callback: (v) => `${v}%` },
          grid: chartGridOptions()
        }
      }
    }
  });
}

function renderXai(xai) {
  const escList = $('escalatorsList');
  const mitList = $('mitigatorsList');

  const renderFactors = (items, emptyMsg, isPos) => {
    if (!items || !items.length) {
      return `<li class="factor-item"><span class="factor-meta">${emptyMsg}</span></li>`;
    }
    return items.map((it) => `
      <li class="factor-item">
        <div>
          <div class="factor-name">${it.display_name}</div>
          <div class="factor-meta">Actual: ${it.actual_value} · Baseline: ${it.baseline_value}</div>
        </div>
        <span class="factor-delta ${isPos ? 'pos' : 'neg'}">
          ${it.contribution >= 0 ? '+' : ''}${(it.contribution * 100).toFixed(1)}%
        </span>
      </li>
    `).join('');
  };

  escList.innerHTML = renderFactors(xai.escalators, 'No significant risk-escalating drivers above baseline.', true);
  mitList.innerHTML = renderFactors(xai.mitigators, 'No strong mitigating signals offsetting risk.', false);

  const attrs = xai.attributions || [];
  const ctx = $('xaiChart');
  if (state.charts.xai) state.charts.xai.destroy();

  state.charts.xai = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: attrs.map((a) => a.name),
      datasets: [{
        label: 'Contribution to Severe Risk (%)',
        data: attrs.map((a) => Number((a.value * 100).toFixed(2))),
        backgroundColor: attrs.map((a) => (a.value >= 0 ? 'rgba(239, 68, 68, 0.85)' : 'rgba(16, 185, 129, 0.85)')),
        borderRadius: 6
      }]
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: {
          ticks: { color: '#94a3b8', callback: (v) => `${v > 0 ? '+' : ''}${v}%` },
          grid: chartGridOptions()
        },
        y: { ticks: { color: '#e2e8f0', font: { size: 11 } }, grid: { display: false } }
      }
    }
  });
}

function renderBulletin(res) {
  const { decision, config, entropy, disagreement } = res;
  const basin = state.data.basins[config.catchment_id] || { name: config.catchment_id, region: 'Mountain Zone', river_name: 'Primary River' };
  const now = new Date().toISOString().replace('T', ' ').slice(0, 19) + ' UTC';
  const line = '='.repeat(68);
  const sub = '-'.repeat(68);

  const text = [
    line,
    '      HILLGUARD-AI MOUNTAIN FLASH-FLOOD EARLY WARNING BULLETIN',
    line,
    `ISSUED AT      : ${now}`,
    `CATCHMENT ID   : ${config.catchment_id}`,
    `BASIN NAME     : ${basin.name}`,
    `REGION         : ${basin.region}`,
    `PRIMARY RIVER  : ${basin.river_name}`,
    sub,
    `ALERT STATUS   : ${decision.status}`,
    `RISK TIER      : ${decision.risk.toUpperCase()}`,
    `CONFIDENCE     : ${(decision.confidence * 100).toFixed(1)}%`,
    `ABSTENTION     : ${decision.abstain ? 'YES (HUMAN VERIFICATION REQUIRED)' : 'NO (CONSENSUS ACHIEVED)'}`,
    `UNCERTAINTY    : Entropy = ${entropy.toFixed(3)} | Disagreement = ${disagreement.toFixed(3)}`,
    sub,
    'HYDROLOGICAL TELEMETRY SNAPSHOT:',
    `  • Latest Hourly Rainfall : ${config.rain_now.toFixed(1)} mm/h`,
    `  • Prior 6h Mean Rainfall : ${config.previous.toFixed(1)} mm/h`,
    `  • Soil Moisture Sat.     : ${(config.soil_moisture * 100).toFixed(0)}%`,
    `  • River Gauge Stage      : ${config.river_stage_m.toFixed(2)} m`,
    `  • Terrain Slope / Elev.  : ${config.slope_deg.toFixed(1)}° / ${Math.round(config.elevation_m)} m`,
    `  • Temp / Humidity        : ${config.temperature_c.toFixed(1)} °C / ${config.humidity_pct.toFixed(0)}%`,
    sub,
    'ASSESSMENT:',
    `  ${decision.message}`,
    '',
    'RECOMMENDED ACTION DIRECTIVE:',
    `  ${decision.action_directive}`,
    line,
    'DISCLAIMER: Academic research prototype trained on synthetic data.',
    'Verify with ground hydrometeorological sensors before evacuation.',
    line
  ].join('\n');

  $('bulletinOutput').textContent = text;
}

// ---------------- GIS Map (Dual Engine: Leaflet + Topographic SVG Radar) ----------------
function getLiveBasinView(cid) {
  const base = state.data.basins[cid];
  if (!base) return null;
  if (state.latestResult && state.latestResult.config.catchment_id === cid) {
    const r = state.latestResult;
    return {
      ...base,
      risk: r.decision.risk,
      status: r.decision.status,
      confidence: r.decision.confidence,
      color: r.decision.color,
      rainfall: r.config.rain_now,
      river_stage: r.config.river_stage_m
    };
  }
  return base;
}

function selectBasinFromMap(cid, fly = false) {
  stopAutoCycle();
  $('basinSelect').value = cid;
  applyBasinTerrain(cid);
  evaluateCurrentConfig();
  if (fly && state.map && state.data.basins[cid]) {
    const b = state.data.basins[cid];
    state.map.flyTo([b.lat, b.lon], 7, { duration: 0.75 });
    if (state.markers[cid]) state.markers[cid].openPopup();
  }
}

function buildPopupHtml(cid, b) {
  const color = getRiskColor(b.risk);
  return `
    <div style="font-family:Inter,sans-serif;min-width:205px;color:#0f172a">
      <strong style="font-size:13px">${b.name}</strong><br/>
      <span style="font-size:11px;color:#475569">${cid} · ${b.region}</span>
      <hr style="margin:6px 0;border:none;border-top:1px solid #cbd5e1"/>
      <div style="font-size:12px;line-height:1.5">
        <b>Risk:</b> <span style="color:${color};font-weight:700">${b.risk}</span> (${(b.confidence * 100).toFixed(1)}%)<br/>
        <b>Rainfall:</b> ${Number(b.rainfall).toFixed(1)} mm/h<br/>
        <b>River:</b> ${b.river_name} (${Number(b.river_stage).toFixed(1)} m)<br/>
        <b>Terrain:</b> ${b.slope_deg}° slope · ${b.elevation_m} m
      </div>
    </div>
  `;
}

function renderBasinTable() {
  const tbody = $('basinTable')?.querySelector('tbody');
  if (!tbody || !state.data) return;
  tbody.innerHTML = '';

  Object.keys(state.data.basins).forEach((cid) => {
    const b = getLiveBasinView(cid);
    const color = getRiskColor(b.risk);
    const tr = document.createElement('tr');
    tr.className = `clickable-row ${cid === state.currentBasin ? 'selected-row' : ''}`;
    tr.innerHTML = `
      <td><strong>${cid}</strong><br/><span style="font-size:0.74rem;color:#94a3b8">${b.name}</span></td>
      <td><span class="risk-badge" style="background:${color}">${b.risk}</span></td>
      <td style="font-family:var(--font-mono)">${(b.confidence * 100).toFixed(0)}%</td>
      <td style="font-family:var(--font-mono)">${Number(b.rainfall).toFixed(1)} mm</td>
    `;
    tr.addEventListener('click', () => selectBasinFromMap(cid, true));
    tbody.appendChild(tr);
  });
}

function setMapMode(mode) {
  state.mapMode = mode;
  const leafletEl = $('gisMap');
  const svgEl = $('svgMapWrap');
  const btnLeaflet = $('mapModeLeaflet');
  const btnSvg = $('mapModeSvg');

  if (mode === 'svg' || typeof L === 'undefined') {
    leafletEl.classList.add('hidden');
    svgEl.classList.remove('hidden');
    btnLeaflet?.classList.remove('active');
    btnSvg?.classList.add('active');
    renderSvgMap();
  } else {
    svgEl.classList.add('hidden');
    leafletEl.classList.remove('hidden');
    btnSvg?.classList.remove('active');
    btnLeaflet?.classList.add('active');
    initLeafletMap();
    if (state.map) {
      setTimeout(() => state.map.invalidateSize(), 60);
      setTimeout(() => state.map.invalidateSize(), 260);
    }
  }
}

function initLeafletMap() {
  if (typeof L === 'undefined') {
    setMapMode('svg');
    return;
  }
  if (state.map) {
    refreshLeafletMarkers();
    return;
  }

  state.map = L.map('gisMap', { zoomControl: true, scrollWheelZoom: true }).setView([23.5, 81.0], 5);

  const osmLayer = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution: '&copy; OpenStreetMap contributors',
    maxZoom: 16
  });

  const cartoDark = L.tileLayer('https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png', {
    attribution: '&copy; OpenStreetMap &copy; CARTO',
    subdomains: 'abcd',
    maxZoom: 16
  });

  let tileErrors = 0;
  let switchedToOsm = false;
  cartoDark.on('tileerror', () => {
    tileErrors++;
    if (tileErrors >= 3 && !switchedToOsm) {
      switchedToOsm = true;
      state.map.removeLayer(cartoDark);
      osmLayer.addTo(state.map);
    }
  });

  let osmErrors = 0;
  osmLayer.on('tileerror', () => {
    osmErrors++;
    if (osmErrors >= 4 && state.mapMode === 'leaflet') {
      setMapMode('svg');
      showToast('Switched to Offline Topo Radar View');
    }
  });

  cartoDark.addTo(state.map);

  const bounds = [];
  Object.keys(state.data.basins).forEach((cid) => {
    const b = getLiveBasinView(cid);
    const color = getRiskColor(b.risk);
    bounds.push([b.lat, b.lon]);

    const marker = L.circleMarker([b.lat, b.lon], {
      radius: 10 + Math.min(10, b.rainfall / 7),
      fillColor: color,
      color: cid === state.currentBasin ? '#38bdf8' : '#ffffff',
      weight: cid === state.currentBasin ? 3.5 : 2,
      opacity: 1,
      fillOpacity: 0.85
    }).addTo(state.map);

    marker.bindTooltip(`${cid}: ${b.name.split(' - ')[1] || b.name}`, {
      direction: 'top',
      offset: [0, -10]
    });
    marker.bindPopup(buildPopupHtml(cid, b));
    marker.on('click', () => selectBasinFromMap(cid, false));

    state.markers[cid] = marker;
  });

  if (bounds.length) {
    state.map.fitBounds(bounds, { padding: [36, 36] });
  }
}

function refreshLeafletMarkers() {
  if (!state.map) return;
  Object.keys(state.data.basins).forEach((cid) => {
    const marker = state.markers[cid];
    if (!marker) return;
    const b = getLiveBasinView(cid);
    const color = getRiskColor(b.risk);
    const isSel = cid === state.currentBasin;
    marker.setStyle({
      fillColor: color,
      color: isSel ? '#38bdf8' : '#ffffff',
      weight: isSel ? 3.5 : 2
    });
    marker.setRadius(10 + Math.min(10, Number(b.rainfall) / 7));
    marker.setPopupContent(buildPopupHtml(cid, b));
  });
}

function renderSvgMap(region = 'all') {
  const wrap = $('svgMapWrap');
  if (!wrap || !state.data) return;

  // Geographic projection bounds (India: Himalayas + Western Ghats)
  const boundsByRegion = {
    all: { minLon: 68, maxLon: 96, minLat: 7.5, maxLat: 36.5 },
    himalayas: { minLon: 74, maxLon: 91, minLat: 25.5, maxLat: 34.5 },
    ghats: { minLon: 72, maxLon: 81, minLat: 8.0, maxLat: 16.5 }
  };
  const bnd = boundsByRegion[region] || boundsByRegion.all;
  const W = 760, H = 500;
  const projX = (lon) => ((lon - bnd.minLon) / (bnd.maxLon - bnd.minLon)) * W;
  const projY = (lat) => H - ((lat - bnd.minLat) / (bnd.maxLat - bnd.minLat)) * H;

  // Approximate India coastline & border polygon (lon, lat)
  const indiaPoly = [
    [68.2, 23.7], [69.5, 22.4], [71.1, 20.8], [72.8, 21.6], [72.8, 19.0],
    [73.5, 16.0], [74.8, 13.0], [76.2, 9.8], [77.5, 8.1], [79.8, 10.3],
    [80.3, 13.1], [82.2, 16.8], [85.8, 19.8], [88.2, 21.8], [89.0, 22.6],
    [88.8, 25.0], [90.2, 25.4], [92.6, 24.0], [94.5, 25.0], [96.0, 27.6],
    [94.8, 29.1], [91.8, 27.8], [88.9, 27.9], [88.1, 27.9], [85.0, 26.8],
    [81.0, 28.4], [79.8, 30.2], [78.8, 32.5], [77.5, 35.5], [74.5, 35.8],
    [73.8, 33.4], [74.8, 31.6], [73.9, 29.9], [70.9, 27.8], [69.5, 24.8]
  ].map(([lon, lat]) => `${projX(lon).toFixed(1)},${projY(lat).toFixed(1)}`).join(' ');

  // Himalayan & Western Ghats topographic arcs
  const himalayaArc = [
    [74.5, 33.6], [76.5, 32.4], [78.5, 31.0], [80.8, 29.8], [84.5, 28.3], [88.5, 27.7], [93.0, 28.2]
  ].map(([lon, lat]) => `${projX(lon).toFixed(1)},${projY(lat).toFixed(1)}`).join(' ');

  const ghatsArc = [
    [73.6, 19.5], [74.1, 16.8], [75.0, 14.2], [76.1, 11.7], [77.1, 9.5]
  ].map(([lon, lat]) => `${projX(lon).toFixed(1)},${projY(lat).toFixed(1)}`).join(' ');

  // Graticule grid
  let gridLines = '';
  for (let lon = 70; lon <= 95; lon += 5) {
    const x = projX(lon);
    gridLines += `<line x1="${x}" y1="0" x2="${x}" y2="${H}" stroke="rgba(148,163,184,0.1)" stroke-dasharray="3 4"/>
      <text x="${x + 4}" y="${H - 8}" fill="#64748b" font-size="10" font-family="JetBrains Mono">${lon}°E</text>`;
  }
  for (let lat = 10; lat <= 35; lat += 5) {
    const y = projY(lat);
    gridLines += `<line x1="0" y1="${y}" x2="${W}" y2="${y}" stroke="rgba(148,163,184,0.1)" stroke-dasharray="3 4"/>
      <text x="8" y="${y - 4}" fill="#64748b" font-size="10" font-family="JetBrains Mono">${lat}°N</text>`;
  }

  // Basin markers
  const nodes = Object.keys(state.data.basins).map((cid) => {
    const b = getLiveBasinView(cid);
    const x = projX(b.lon);
    const y = projY(b.lat);
    const color = getRiskColor(b.risk);
    const isSel = cid === state.currentBasin;
    const r = isSel ? 11 : 8.5;
    const shortName = b.name.split(' - ')[1] || b.name;
    // Offset overlapping Uttarakhand/Himachal labels cleanly
    const labelOffsets = {
      BASIN_01: [14, -4],
      BASIN_02: [-14, 14],
      BASIN_03: [14, 4],
      BASIN_04: [14, 4],
      BASIN_05: [14, -10],
      BASIN_06: [14, 14]
    };
    const [dx, dy] = labelOffsets[cid] || [14, 4];
    const anchor = dx < 0 ? 'end' : 'start';

    return `
      <g class="svg-basin-node" data-cid="${cid}" transform="translate(${x.toFixed(1)}, ${y.toFixed(1)})">
        <circle class="halo" r="${r + 4}" fill="none" stroke="${color}" stroke-width="2" />
        <circle r="${r}" fill="${color}" stroke="${isSel ? '#38bdf8' : '#ffffff'}" stroke-width="${isSel ? 3 : 1.8}" />
        <text x="${dx}" y="${dy}" text-anchor="${anchor}" fill="#f8fafc" font-size="11.5" font-weight="700" font-family="Inter,sans-serif" style="paint-order:stroke;stroke:#070d19;stroke-width:3px;">
          ${shortName}
        </text>
      </g>
    `;
  }).join('');

  wrap.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet" role="img" aria-label="Monitored Himalayan and Western Ghats Catchments Map">
      <defs>
        <linearGradient id="indiaFill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#1e293b" stop-opacity="0.92" />
          <stop offset="100%" stop-color="#0f172a" stop-opacity="0.92" />
        </linearGradient>
      </defs>
      ${gridLines}
      <polygon points="${indiaPoly}" fill="url(#indiaFill)" stroke="#38bdf8" stroke-opacity="0.45" stroke-width="1.6" />
      <polyline points="${himalayaArc}" fill="none" stroke="#94a3b8" stroke-opacity="0.45" stroke-width="7" stroke-linecap="round" stroke-linejoin="round" />
      <polyline points="${ghatsArc}" fill="none" stroke="#34d399" stroke-opacity="0.35" stroke-width="6" stroke-linecap="round" stroke-linejoin="round" />
      <text x="${projX(83).toFixed(1)}" y="${projY(30.4).toFixed(1)}" fill="#94a3b8" font-size="10.5" font-weight="700" letter-spacing="2">HIMALAYAN ARC</text>
      <text x="${projX(72.3).toFixed(1)}" y="${projY(14.5).toFixed(1)}" fill="#6ee7b7" font-size="10" font-weight="700" letter-spacing="1.5" transform="rotate(66 ${projX(72.3).toFixed(1)} ${projY(14.5).toFixed(1)})">WESTERN GHATS</text>
      ${nodes}
    </svg>
    <div id="svgTooltip" class="svg-tooltip"></div>
  `;

  const tip = $('svgTooltip');
  wrap.querySelectorAll('.svg-basin-node').forEach((el) => {
    const cid = el.dataset.cid;
    const b = getLiveBasinView(cid);
    el.addEventListener('mouseenter', (ev) => {
      const color = getRiskColor(b.risk);
      tip.innerHTML = `
        <strong>${b.name}</strong><br/>
        <span style="color:#94a3b8">${cid} · ${b.region}</span>
        <div style="margin-top:5px;font-family:var(--font-mono);font-size:0.74rem">
          Risk: <b style="color:${color}">${b.risk}</b> (${(b.confidence * 100).toFixed(1)}%)<br/>
          Rain: ${Number(b.rainfall).toFixed(1)} mm/h · Slope: ${b.slope_deg}°<br/>
          Elev: ${b.elevation_m} m · ${b.river_name}
        </div>
      `;
      tip.style.display = 'block';
      const rect = wrap.getBoundingClientRect();
      tip.style.left = `${Math.min(rect.width - 210, Math.max(12, ev.clientX - rect.left + 14))}px`;
      tip.style.top = `${Math.max(12, ev.clientY - rect.top - 12)}px`;
    });
    el.addEventListener('mouseleave', () => {
      tip.style.display = 'none';
    });
    el.addEventListener('click', () => {
      selectBasinFromMap(cid, false);
      showToast(`Selected ${b.name}`);
    });
  });
}

function focusMapRegion(region) {
  if (state.mapMode === 'svg' || !state.map) {
    renderSvgMap(region);
    return;
  }
  if (region === 'himalayas') {
    state.map.flyTo([29.8, 82.0], 6, { duration: 0.75 });
  } else if (region === 'ghats') {
    state.map.flyTo([11.685, 76.132], 8, { duration: 0.75 });
  } else {
    const bounds = Object.values(state.data.basins).map((b) => [b.lat, b.lon]);
    state.map.fitBounds(bounds, { padding: [36, 36] });
  }
}

function initMap() {
  renderBasinTable();
  if (typeof L !== 'undefined' && state.mapMode === 'leaflet') {
    initLeafletMap();
    setTimeout(() => state.map && state.map.invalidateSize(), 60);
    setTimeout(() => state.map && state.map.invalidateSize(), 260);
  } else {
    setMapMode('svg');
  }
}

function syncActiveBasinOnMap() {
  renderBasinTable();
  refreshLeafletMarkers();
  if (state.mapMode === 'svg') {
    renderSvgMap();
  }
}

function renderSelectedBasinCard(cid) {
  const b = getLiveBasinView(cid);
  if (!b) return;
  $('basinCardName').textContent = `📍 ${b.name}`;
  $('basinCardRegion').textContent = `${b.region} · ${b.river_name}`;
  $('basinSpecs').innerHTML = `
    <div class="spec-box"><span>Elevation</span><strong>${b.elevation_m} m</strong></div>
    <div class="spec-box"><span>Mean Slope</span><strong>${b.slope_deg}°</strong></div>
    <div class="spec-box"><span>Drainage Density</span><strong>${b.drainage_density} km/km²</strong></div>
    <div class="spec-box"><span>Critical Stage</span><strong>${b.critical_river_stage_m} m</strong></div>
  `;
}

// ---------------- Comparison Tab ----------------
function renderComparison() {
  const keyA = $('compareA').value;
  const keyB = $('compareB').value;
  const sA = state.data.scenarios[keyA];
  const sB = state.data.scenarios[keyB];
  if (!sA || !sB) return;

  const summaryHtml = (s) => `
    <div class="spec-box"><span>Risk</span><strong style="color:${s.decision.color}">${s.decision.risk}</strong></div>
    <div class="spec-box"><span>Confidence</span><strong>${(s.decision.confidence * 100).toFixed(1)}%</strong></div>
    <div class="spec-box"><span>Entropy</span><strong>${s.entropy.toFixed(3)}</strong></div>
  `;
  $('compareASummary').innerHTML = summaryHtml(sA);
  $('compareBSummary').innerHTML = summaryHtml(sB);

  const ctx = $('compareChart');
  if (state.charts.compare) state.charts.compare.destroy();

  state.charts.compare = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: state.data.class_names,
      datasets: [
        {
          label: `A: ${keyA}`,
          data: sA.probs.map((p) => Number((p * 100).toFixed(1))),
          backgroundColor: 'rgba(56, 189, 248, 0.82)',
          borderRadius: 6
        },
        {
          label: `B: ${keyB}`,
          data: sB.probs.map((p) => Number((p * 100).toFixed(1))),
          backgroundColor: 'rgba(249, 115, 22, 0.82)',
          borderRadius: 6
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: '#cbd5e1' } } },
      scales: {
        x: { ticks: { color: '#e2e8f0' }, grid: { display: false } },
        y: {
          min: 0, max: 100,
          ticks: { color: '#94a3b8', callback: (v) => `${v}%` },
          grid: chartGridOptions()
        }
      }
    }
  });
}

// ---------------- Benchmarks Tab ----------------
function renderBenchmarks() {
  const ev = state.data.evaluation;
  const sp = ev.spatial_holdout;

  $('benchmarkKpis').innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Test Accuracy</div>
      <div class="kpi-value" style="color:#38bdf8">${(ev.accuracy * 100).toFixed(1)}%</div>
      <div class="kpi-sub">Chronological hold-out (1,800 hrs)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Balanced Accuracy</div>
      <div class="kpi-value" style="color:#34d399">${(ev.balanced_accuracy * 100).toFixed(1)}%</div>
      <div class="kpi-sub">Macro-averaged class recall</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Macro F1 Score</div>
      <div class="kpi-value" style="color:#a78bfa">${ev.macro_f1.toFixed(3)}</div>
      <div class="kpi-sub">Severe F1: ${ev.severe_class_recall.toFixed(3)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Mean Entropy</div>
      <div class="kpi-value">${ev.mean_entropy.toFixed(3)}</div>
      <div class="kpi-sub">Disagreement: ${ev.mean_model_disagreement.toFixed(3)}</div>
    </div>
  `;

  if (sp) {
    $('spatialHoldoutCard').innerHTML = `
      <div>
        <div class="kpi-label" style="color:#7dd3fc">🌍 Spatial Leave-One-Basin-Out Generalization</div>
        <p style="margin:6px 0 0;font-size:0.9rem;color:#e2e8f0">
          Zero-shot evaluation on completely unseen catchment <strong>${sp.held_out_basin} (Mandakini - Rudraprayag)</strong>
        </p>
      </div>
      <div style="display:flex;gap:14px;flex-wrap:wrap">
        <div class="spec-box"><span>Spatial Macro F1</span><strong style="color:#34d399">${sp.macro_f1.toFixed(3)}</strong></div>
        <div class="spec-box"><span>Balanced Accuracy</span><strong>${(sp.balanced_accuracy * 100).toFixed(1)}%</strong></div>
        <div class="spec-box"><span>Severe Recall</span><strong style="color:#fbbf24">${(sp.severe_recall * 100).toFixed(1)}%</strong></div>
      </div>
    `;
  }

  // Ablation Table & Chart
  const abl = state.data.ablation || [];
  const tbody = $('ablationTable').querySelector('tbody');
  tbody.innerHTML = abl.map((r) => `
    <tr>
      <td><strong>${r.experiment.replace(/_/g, ' ')}</strong></td>
      <td style="font-family:var(--font-mono)">${r.feature_count}</td>
      <td style="font-family:var(--font-mono);color:#38bdf8;font-weight:700">${r.macro_f1}</td>
      <td style="font-family:var(--font-mono)">${r.balanced_accuracy}</td>
      <td style="font-family:var(--font-mono);color:#34d399">${r.severe_recall}</td>
    </tr>
  `).join('');

  const ctx = $('ablationChart');
  if (state.charts.ablation) state.charts.ablation.destroy();
  state.charts.ablation = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: abl.map((r) => r.experiment.replace(/^\d+_/, '').replace(/_/g, ' ')),
      datasets: [
        {
          label: 'Macro F1',
          data: abl.map((r) => parseFloat(r.macro_f1)),
          backgroundColor: 'rgba(56, 189, 248, 0.85)',
          borderRadius: 6
        },
        {
          label: 'Severe Recall',
          data: abl.map((r) => parseFloat(r.severe_recall)),
          backgroundColor: 'rgba(16, 185, 129, 0.85)',
          borderRadius: 6
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: '#cbd5e1' } } },
      scales: {
        x: { ticks: { color: '#cbd5e1', font: { size: 10 } }, grid: { display: false } },
        y: { min: 0.75, max: 1.0, ticks: { color: '#94a3b8' }, grid: chartGridOptions() }
      }
    }
  });

  // Confusion Matrix Heatmap
  const cm = state.data.confusion_matrix;
  const maxVal = Math.max(...cm.matrix.flat());
  let html = '<div class="cm-grid"><div class="cm-header">Actual \\ Pred</div>';
  cm.labels.forEach((l) => { html += `<div class="cm-header">${l}</div>`; });
  cm.matrix.forEach((row, rIdx) => {
    html += `<div class="cm-row-label">${cm.labels[rIdx]}</div>`;
    row.forEach((val, cIdx) => {
      const ratio = maxVal ? val / maxVal : 0;
      const isDiag = rIdx === cIdx;
      const bg = isDiag
        ? `rgba(14, 165, 233, ${0.18 + ratio * 0.72})`
        : val > 0 ? `rgba(239, 68, 68, ${0.18 + Math.min(0.6, ratio * 2.5)})` : 'rgba(15, 23, 42, 0.65)';
      html += `<div class="cm-cell" style="background:${bg}">${val}</div>`;
    });
  });
  html += '</div>';
  $('confusionMatrix').innerHTML = html;
}

// ---------------- Preset & Control Wiring ----------------
function renderPresetCards() {
  const container = $('presetCards');
  container.innerHTML = Object.entries(state.data.scenarios).map(([name, scen]) => {
    const c = scen.config;
    const isActive = name === state.currentPreset;
    return `
      <button type="button" class="preset-card ${isActive ? 'active' : ''}" data-preset="${name}">
        <div>
          <div class="preset-card-title">${name}</div>
          <div class="preset-card-meta">${c.rain_now} mm/h · Soil ${Math.round(c.soil * 100)}% · Stage ${c.river}m</div>
        </div>
        <span class="preset-dot" style="background:${scen.decision.color}" title="${scen.decision.risk}"></span>
      </button>
    `;
  }).join('');

  container.querySelectorAll('.preset-card').forEach((btn) => {
    btn.addEventListener('click', () => {
      stopAutoCycle();
      applyPreset(btn.dataset.preset);
      evaluateCurrentConfig();
    });
  });
}

function applyBasinTerrain(cid) {
  const b = state.data.basins[cid];
  if (!b || !state.activeConfig) return;
  state.currentBasin = cid;
  state.activeConfig = {
    ...state.activeConfig,
    catchment_id: cid,
    slope_deg: b.slope_deg,
    elevation_m: b.elevation_m,
    drainage_density: b.drainage_density
  };
  renderPresetTelemetry();
}

function applyPreset(name) {
  const scen = state.data.scenarios[name];
  if (!scen) return;
  const c = scen.config;
  state.currentPreset = name;
  state.currentBasin = c.catchment_id;
  $('presetDesc').textContent = c.desc;
  $('basinSelect').value = c.catchment_id;

  state.activeConfig = {
    catchment_id: c.catchment_id,
    rain_now: c.rain_now,
    previous: c.previous,
    soil_moisture: c.soil,
    river_stage_m: c.river,
    slope_deg: c.slope,
    elevation_m: c.elevation,
    drainage_density: c.drainage,
    temperature_c: c.temp,
    humidity_pct: c.humidity
  };

  document.querySelectorAll('.preset-card').forEach((card) => {
    card.classList.toggle('active', card.dataset.preset === name);
  });
  renderPresetTelemetry();
}

function stopAutoCycle() {
  if (state.autoCycleTimer) {
    clearInterval(state.autoCycleTimer);
    state.autoCycleTimer = null;
    const btn = $('autoCycleBtn');
    if (btn) {
      btn.classList.remove('active');
      btn.textContent = '▶ Auto-Demo';
    }
  }
}

function toggleAutoCycle() {
  const btn = $('autoCycleBtn');
  if (state.autoCycleTimer) {
    stopAutoCycle();
    showToast('Auto-Demo paused');
    return;
  }
  const names = Object.keys(state.data.scenarios);
  let idx = names.indexOf(state.currentPreset);
  btn.classList.add('active');
  btn.textContent = '⏸ Stop Demo';
  showToast('Auto-Demo cycling presets every 4s');
  state.autoCycleTimer = setInterval(() => {
    idx = (idx + 1) % names.length;
    applyPreset(names[idx]);
    evaluateCurrentConfig();
  }, 4000);
}

function wireEvents() {
  // Tabs
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn').forEach((b) => {
        b.classList.remove('active');
        b.setAttribute('aria-selected', 'false');
      });
      document.querySelectorAll('.tab-panel').forEach((p) => p.classList.remove('active'));
      btn.classList.add('active');
      btn.setAttribute('aria-selected', 'true');
      const target = btn.dataset.tab;
      $(`tab-${target}`).classList.add('active');

      if (target === 'map') {
        initMap();
        setTimeout(() => state.map && state.map.invalidateSize(), 120);
      }
      if (target === 'compare') renderComparison();
    });
  });

  // Auto-Demo toggle
  $('autoCycleBtn').addEventListener('click', toggleAutoCycle);

  // Map toolbar controls
  $('mapModeLeaflet')?.addEventListener('click', () => setMapMode('leaflet'));
  $('mapModeSvg')?.addEventListener('click', () => setMapMode('svg'));
  $('focusAllBtn')?.addEventListener('click', () => focusMapRegion('all'));
  $('focusHimalayasBtn')?.addEventListener('click', () => focusMapRegion('himalayas'));
  $('focusGhatsBtn')?.addEventListener('click', () => focusMapRegion('ghats'));

  // Basin dropdown
  $('basinSelect').addEventListener('change', (e) => {
    stopAutoCycle();
    applyBasinTerrain(e.target.value);
    evaluateCurrentConfig();
  });

  // Policy segmented buttons
  document.querySelectorAll('.policy-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.policy-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.currentPolicy = btn.dataset.policy;
      renderPresetTelemetry();
      evaluateCurrentConfig();
    });
  });

  // Comparison selects
  $('compareA').addEventListener('change', renderComparison);
  $('compareB').addEventListener('change', renderComparison);

  // Bulletin actions
  $('copyBulletinBtn').addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText($('bulletinOutput').textContent);
      showToast('Emergency bulletin copied to clipboard');
    } catch {
      showToast('Copy failed — please select text manually');
    }
  });

  $('downloadBulletinBtn').addEventListener('click', () => {
    const text = $('bulletinOutput').textContent;
    const cid = $('basinSelect').value;
    const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `HILLGUARD_BULLETIN_${cid}_${new Date().toISOString().slice(0, 16).replace(/[:T]/g, '_')}.txt`;
    a.click();
    URL.revokeObjectURL(a.href);
    showToast('Bulletin downloaded (.txt)');
  });
}

// ---------------- Bootstrap ----------------
async function init() {
  try {
    const resp = await fetch('precomputed_data.json');
    if (!resp.ok) throw new Error('Unable to load precomputed_data.json');
    state.data = await resp.json();
  } catch (err) {
    $('alertStatus').textContent = 'Initialization Error';
    $('alertMessage').textContent = err.message;
    return;
  }

  // Probe live FastAPI backend
  const statusEl = $('engineStatus');
  try {
    const h = await fetch('/health', { signal: AbortSignal.timeout(1800) });
    if (h.ok) {
      const info = await h.json();
      if (info.model_loaded) {
        state.apiOnline = true;
        statusEl.className = 'engine-pill status-live';
        statusEl.querySelector('.label').textContent = 'Live ML Ensemble';
        $('apiDocsLink').classList.remove('hidden');
      }
    }
  } catch {
    // Expected when hosted statically on Vercel
  }

  if (!state.apiOnline) {
    statusEl.className = 'engine-pill status-static';
    statusEl.querySelector('.label').textContent = 'Interactive Edge Engine';
  }

  // Populate preset cards and dropdowns
  const presetNames = Object.keys(state.data.scenarios);
  renderPresetCards();
  $('compareA').innerHTML = presetNames.map((n, i) => `<option value="${n}" ${i === 2 ? 'selected' : ''}>${n}</option>`).join('');
  $('compareB').innerHTML = presetNames.map((n, i) => `<option value="${n}" ${i === 0 ? 'selected' : ''}>${n}</option>`).join('');

  $('basinSelect').innerHTML = Object.entries(state.data.basins)
    .map(([cid, b]) => `<option value="${cid}">${cid}: ${b.name}</option>`)
    .join('');

  wireEvents();
  applyPreset(presetNames[0]);
  renderBenchmarks();
  await evaluateCurrentConfig();
}

document.addEventListener('DOMContentLoaded', init);
