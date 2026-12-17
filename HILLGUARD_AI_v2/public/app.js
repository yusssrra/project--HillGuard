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
  latestResult: null,
  charts: {},
  map: null,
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
  return {
    catchment_id: $('basinSelect').value,
    rain_now: parseFloat($('rainNow').value),
    previous: parseFloat($('rainPrior').value),
    soil_moisture: parseFloat($('soil').value),
    river_stage_m: parseFloat($('river').value),
    slope_deg: parseFloat($('slope').value),
    elevation_m: parseFloat($('elevation').value),
    drainage_density: parseFloat($('drainage').value),
    temperature_c: parseFloat($('temp').value),
    humidity_pct: parseFloat($('humidity').value),
    entropy_limit: parseFloat($('entropyLimit').value),
    disagreement_limit: parseFloat($('disagreementLimit').value)
  };
}

function updateSliderOutputs() {
  $('entropyLimitVal').textContent = parseFloat($('entropyLimit').value).toFixed(2);
  $('disagreementLimitVal').textContent = parseFloat($('disagreementLimit').value).toFixed(2);
  $('rainNowVal').textContent = `${parseFloat($('rainNow').value).toFixed(1)} mm/h`;
  $('rainPriorVal').textContent = `${parseFloat($('rainPrior').value).toFixed(1)} mm/h`;
  $('soilVal').textContent = `${Math.round(parseFloat($('soil').value) * 100)}%`;
  $('riverVal').textContent = `${parseFloat($('river').value).toFixed(1)} m`;
  $('slopeVal').textContent = `${parseFloat($('slope').value).toFixed(1)}°`;
  $('elevationVal').textContent = `${Math.round(parseFloat($('elevation').value))} m`;
  $('drainageVal').textContent = `${parseFloat($('drainage').value).toFixed(1)} km/km²`;
  $('tempVal').textContent = `${parseFloat($('temp').value).toFixed(1)} °C`;
  $('humidityVal').textContent = `${Math.round(parseFloat($('humidity').value))}%`;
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

// ---------------- GIS Map ----------------
function initMap() {
  if (state.map || typeof L === 'undefined') return;

  state.map = L.map('gisMap', { zoomControl: true }).setView([27.2, 80.5], 5);

  L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
    attribution: '&copy; OpenStreetMap &copy; CARTO',
    subdomains: 'abcd',
    maxZoom: 14
  }).addTo(state.map);

  const tbody = $('basinTable').querySelector('tbody');
  tbody.innerHTML = '';

  Object.entries(state.data.basins).forEach(([cid, b]) => {
    const color = getRiskColor(b.risk);
    const marker = L.circleMarker([b.lat, b.lon], {
      radius: 10 + Math.min(10, b.rainfall / 6),
      fillColor: color,
      color: '#ffffff',
      weight: 2,
      opacity: 0.95,
      fillOpacity: 0.8
    }).addTo(state.map);

    marker.bindPopup(`
      <div style="font-family:Inter,sans-serif;min-width:190px;color:#0f172a">
        <strong style="font-size:13px">${b.name}</strong><br/>
        <span style="font-size:11px;color:#475569">${b.region}</span>
        <hr style="margin:6px 0;border:none;border-top:1px solid #cbd5e1"/>
        <div style="font-size:12px">
          <b>Risk:</b> <span style="color:${color};font-weight:700">${b.risk}</span> (${(b.confidence * 100).toFixed(1)}%)<br/>
          <b>Rainfall:</b> ${b.rainfall} mm/h<br/>
          <b>Slope:</b> ${b.slope_deg}° · <b>Elev:</b> ${b.elevation_m} m
        </div>
      </div>
    `);

    marker.on('click', () => {
      $('basinSelect').value = cid;
      applyBasinTerrain(cid);
      evaluateCurrentConfig();
    });

    state.markers[cid] = marker;

    const tr = document.createElement('tr');
    tr.className = 'clickable-row';
    tr.innerHTML = `
      <td><strong>${cid}</strong><br/><span style="font-size:0.74rem;color:#94a3b8">${b.name}</span></td>
      <td><span class="risk-badge" style="background:${color}">${b.risk}</span></td>
      <td style="font-family:var(--font-mono)">${(b.confidence * 100).toFixed(0)}%</td>
      <td style="font-family:var(--font-mono)">${b.rainfall} mm</td>
    `;
    tr.addEventListener('click', () => {
      $('basinSelect').value = cid;
      applyBasinTerrain(cid);
      evaluateCurrentConfig();
      state.map.flyTo([b.lat, b.lon], 7, { duration: 0.8 });
      marker.openPopup();
    });
    tbody.appendChild(tr);
  });
}

function renderSelectedBasinCard(cid) {
  const b = state.data.basins[cid];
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
function applyBasinTerrain(cid) {
  const b = state.data.basins[cid];
  if (!b) return;
  $('slope').value = b.slope_deg;
  $('elevation').value = b.elevation_m;
  $('drainage').value = b.drainage_density;
  updateSliderOutputs();
}

function applyPreset(name) {
  const scen = state.data.scenarios[name];
  if (!scen) return;
  const c = scen.config;
  state.currentPreset = name;
  $('presetDesc').textContent = c.desc;
  $('basinSelect').value = c.catchment_id;
  $('rainNow').value = c.rain_now;
  $('rainPrior').value = c.previous;
  $('soil').value = c.soil;
  $('river').value = c.river;
  $('slope').value = c.slope;
  $('elevation').value = c.elevation;
  $('drainage').value = c.drainage;
  $('temp').value = c.temp;
  $('humidity').value = c.humidity;
  updateSliderOutputs();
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

  // Preset & Basin
  $('presetSelect').addEventListener('change', (e) => {
    applyPreset(e.target.value);
    evaluateCurrentConfig();
  });

  $('basinSelect').addEventListener('change', (e) => {
    applyBasinTerrain(e.target.value);
    evaluateCurrentConfig();
  });

  $('policySelect').addEventListener('change', (e) => {
    const p = POLICY_PRESETS[e.target.value];
    if (p) {
      $('entropyLimit').value = p.entropy;
      $('disagreementLimit').value = p.disagreement;
      updateSliderOutputs();
      evaluateCurrentConfig();
    }
  });

  // Sliders (live display + debounced evaluation)
  let debounceTimer;
  document.querySelectorAll('input[type="range"]').forEach((inp) => {
    inp.addEventListener('input', () => {
      updateSliderOutputs();
      clearTimeout(debounceTimer);
      debounceTimer = setTimeout(() => evaluateCurrentConfig(), 180);
    });
  });

  $('runSimBtn').addEventListener('click', () => {
    evaluateCurrentConfig();
    showToast('Risk evaluation updated');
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

  // Populate dropdowns
  const presetNames = Object.keys(state.data.scenarios);
  $('presetSelect').innerHTML = presetNames.map((n) => `<option value="${n}">${n}</option>`).join('');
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
