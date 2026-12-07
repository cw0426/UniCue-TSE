let BUNDLE = null;
let audioChart = null;
let spatialBarChart = null;
let neuralWindowChart = null;
let hmmSwitchChart = null;

const SYS_LABELS = {
  MIXTURE: { name: "Mixture (Input)", badge: "" },
  wesep_bsrnn: { name: "WeSep BSRNN", badge: '<span class="model-badge b-disc">Emb · D</span>' },
  usef_tse: { name: "USEF-TSE", badge: '<span class="model-badge b-disc">Emb-Free · D</span>' },
  lauratse: { name: "LauraTSE", badge: '<span class="model-badge b-gen">Codec LM · G</span>' },
  usef_laura_tse: { name: "USEF-Laura-TSE", badge: '<span class="model-badge b-dg">Synergy · D+G</span>' },
};

const fmt = (v, digits = 2, suffix = "") => (v === null || v === undefined || Number.isNaN(v)) ? "—" : `${Number(v).toFixed(digits)}${suffix}`;

async function init() {
  const resp = await fetch("assets/data/demo_bundle.json?v=2");
  if (!resp.ok) throw new Error("HTTP " + resp.status);
  BUNDLE = await resp.json();
  for (const [name, fn, data] of [
    ["audio", renderAudioSection, BUNDLE.audio],
    ["spatial", renderSpatialSection, BUNDLE.spatial],
    ["neural", renderNeuralSection, BUNDLE.neural],
  ]) {
    try {
      fn(data);
    } catch (e) {
      console.error("Failed rendering " + name + ":", e);
    }
  }
}

function safeChart(canvasId, config) {
  if (typeof Chart === "undefined") {
    console.warn("Chart.js not loaded; skipping chart:", canvasId);
    return null;
  }
  try {
    return new Chart(document.getElementById(canvasId), config);
  } catch (e) {
    console.error("Chart error on " + canvasId + ":", e);
    return null;
  }
}

/* ==================== TRACK A: AUDIO ==================== */
function renderAudioSection(audio) {
  const splitKeys = Object.keys(audio.tables);
  const tabsEl = document.getElementById("audio-split-tabs");
  tabsEl.innerHTML = "";

  splitKeys.forEach((k, idx) => {
    const btn = document.createElement("button");
    btn.className = `tab-btn audio ${idx === 0 ? "active" : ""}`;
    btn.textContent = audio.tables[k].label;
    btn.onclick = () => {
      tabsEl.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      updateAudioTableAndChart(audio.tables[k]);
    };
    tabsEl.appendChild(btn);
  });
  updateAudioTableAndChart(audio.tables[splitKeys[0]]);

  const demoTabs = document.getElementById("audio-demo-tabs");
  demoTabs.innerHTML = "";
  audio.demos.forEach((d, idx) => {
    const btn = document.createElement("button");
    btn.className = `tab-btn audio ${idx === 0 ? "active" : ""}`;
    btn.textContent = `${d.split_label} · ${d.tag}`;
    btn.onclick = () => {
      demoTabs.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      renderAudioDemoPlayers(d);
    };
    demoTabs.appendChild(btn);
  });
  if (audio.demos.length) renderAudioDemoPlayers(audio.demos[0]);
}

function updateAudioTableAndChart(tbl) {
  const sysKeys = Object.keys(tbl.systems);
  const hasRef = tbl.systems[sysKeys[0]]?.si_sdr !== null && tbl.systems[sysKeys[0]]?.si_sdr !== undefined;

  const candKeys = sysKeys.filter(k => k !== "MIXTURE");
  const bestOf = (field, higher = true) => {
    const vals = candKeys.map(k => tbl.systems[k]?.[field]).filter(v => v !== null && v !== undefined);
    if (!vals.length) return null;
    return higher ? Math.max(...vals) : Math.min(...vals);
  };
  const bSdr = bestOf("si_sdr", true);
  const bPesq = bestOf("pesq", true);
  const bDns = bestOf("dnsmos_ovrl", true);
  const bSim = bestOf("spk_sim", true);
  const bWer = bestOf("dwer", false);

  const cell = (val, best, digits = 2, suffix = "") => {
    if (val === null || val === undefined) return "<td>—</td>";
    const cls = (best !== null && Math.abs(val - best) < 1e-4) ? ' class="best-val"' : "";
    return `<td${cls}>${Number(val).toFixed(digits)}${suffix}</td>`;
  };

  let html = `<table><thead><tr>
    <th>模型</th>
    ${hasRef ? "<th>SI-SDR ↑</th><th>PESQ ↑</th>" : ""}
    <th>DNSMOS ↑</th><th>Spk Sim ↑</th><th>dWER ↓</th>${hasRef ? "<th>混淆率 ↓</th>" : ""}
  </tr></thead><tbody>`;

  sysKeys.forEach(k => {
    const s = tbl.systems[k] || {};
    const meta = SYS_LABELS[k] || { name: k, badge: "" };
    const conf = (s.confusion_rate !== null && s.confusion_rate !== undefined) ? `${(s.confusion_rate * 100).toFixed(1)}%` : "—";
    html += `<tr>
      <td>${meta.name}${meta.badge}</td>
      ${hasRef ? ((k === "lauratse" || k === "usef_laura_tse") ? '<td title="Generative codec resynthesis does not align waveform phase">—*</td>' : cell(s.si_sdr, k === "MIXTURE" ? null : bSdr, 2)) + cell(s.pesq, k === "MIXTURE" ? null : bPesq, 2) : ""}
      ${cell(s.dnsmos_ovrl, k === "MIXTURE" ? null : bDns, 3)}
      ${cell(s.spk_sim, k === "MIXTURE" ? null : bSim, 3)}
      ${cell(s.dwer !== null && s.dwer !== undefined ? s.dwer * 100 : null, k === "MIXTURE" ? null : (bWer !== null ? bWer * 100 : null), 1, "%")}
      ${hasRef ? `<td>${conf}</td>` : ""}
    </tr>`;
  });
  html += "</tbody></table>" + (hasRef ? '<p style="font-size:0.76rem;color:var(--text-muted);margin-top:8px;">* 编解码生成式模型（LauraTSE / USEF-Laura-TSE）不保留采样级相位对齐，依据综述表 IV 以 DNSMOS、PESQ、Spk Sim 与 dWER 评测。</p>' : "");
  document.getElementById("audio-table-wrap").innerHTML = html;

  const labels = sysKeys.map(k => (SYS_LABELS[k]?.name || k).replace(" (Input)", ""));
  const dnsVals = sysKeys.map(k => tbl.systems[k]?.dnsmos_ovrl || 0);
  const simVals = sysKeys.map(k => (tbl.systems[k]?.spk_sim || 0) * 4.0);
  const werVals = sysKeys.map(k => Math.max(0, 1 - (tbl.systems[k]?.dwer || 0)) * 4.0);

  if (audioChart) audioChart.destroy();
  audioChart = safeChart("audioChart", {
    type: "bar",
    data: {
      labels,
      datasets: [
        { label: "DNSMOS OVRL (0–5)", data: dnsVals, backgroundColor: "#2563eb", borderRadius: 6 },
        { label: "Speaker Sim (×4)", data: simVals, backgroundColor: "#059669", borderRadius: 6 },
        { label: "Intelligibility (1−dWER, ×4)", data: werVals, backgroundColor: "#8b5cf6", borderRadius: 6 },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { position: "top" } },
      scales: { y: { beginAtZero: true, max: 4.5 } },
    },
  });
}

function renderAudioDemoPlayers(demo) {
  const metaEl = document.getElementById("audio-demo-meta");
  metaEl.innerHTML = demo.transcript
    ? `<div class="transcript-box"><strong>官方参考转写（REAL-T Ground Truth）：</strong> "${demo.transcript}"</div>`
    : `<div style="font-size:0.84rem;color:var(--text-muted);margin-bottom:12px;">样本 ID: <code>${demo.trial_id}</code> · 性别组合: <strong>${demo.genders}</strong></div>`;

  const items = [
    { key: "mix", title: "混合语音 (Mixture)", mKey: "MIXTURE", hl: false },
    { key: "enroll", title: "参考注册语音 (Enrollment)", mKey: null, hl: false },
    { key: "target", title: "纯净目标语音 (Ground Truth)", mKey: null, hl: false },
    { key: "wesep_bsrnn", title: "WeSep BSRNN (嵌入·判别)", mKey: "wesep_bsrnn", hl: false },
    { key: "usef_tse", title: "USEF-TSE (无嵌入·判别)", mKey: "usef_tse", hl: true },
    { key: "lauratse", title: "LauraTSE (编解码 LM·生成)", mKey: "lauratse", hl: false },
    { key: "usef_laura_tse", title: "USEF-Laura-TSE (判别+生成)", mKey: "usef_laura_tse", hl: true },
  ];

  const grid = document.getElementById("audio-demo-players");
  grid.innerHTML = "";
  items.forEach(it => {
    if (!demo.files[it.key]) return;
    const m = it.mKey ? (demo.metrics[it.mKey] || {}) : {};
    let chips = "";
    if (m.si_sdr !== undefined && m.si_sdr !== null) chips += `<span class="m-chip good">SI-SDR ${m.si_sdr.toFixed(1)} dB</span>`;
    if (m.dnsmos_ovrl !== undefined && m.dnsmos_ovrl !== null) chips += `<span class="m-chip">DNSMOS ${m.dnsmos_ovrl.toFixed(2)}</span>`;
    if (m.spk_sim !== undefined && m.spk_sim !== null) chips += `<span class="m-chip">Sim ${m.spk_sim.toFixed(2)}</span>`;
    if (m.dwer !== undefined && m.dwer !== null) chips += `<span class="m-chip">dWER ${(m.dwer * 100).toFixed(0)}%</span>`;

    const div = document.createElement("div");
    div.className = `audio-item ${it.hl ? "highlight" : ""}`;
    div.innerHTML = `
      <div class="audio-title">${it.title}</div>
      <audio controls preload="none" src="${demo.files[it.key]}"></audio>
      ${chips ? `<div class="metric-chips">${chips}</div>` : ""}
    `;
    grid.appendChild(div);
  });
}

/* ==================== TRACK B: SPATIAL ==================== */
function renderSpatialSection(sp) {
  const ovL = sp.lspex.overall || {};
  const ovM = sp.mask_mvdr.overall || {};
  const gain = (ovL.si_sdr - ovM.si_sdr).toFixed(2);

  document.getElementById("spatial-stat-row").innerHTML = `
    <div class="stat-box"><div class="label">L-SpEx Overall SI-SDR</div><div class="val">${fmt(ovL.si_sdr, 2)} dB</div><div class="sub">${gain >= 0 ? "+" : ""}${gain} dB vs Mask-MVDR</div></div>
    <div class="stat-box"><div class="label">Target DoA MAE</div><div class="val">${fmt(ovL.doa_mae, 1)}°</div><div class="sub">181-class 声纹定位</div></div>
    <div class="stat-box"><div class="label">DoA Acc @ 10°</div><div class="val">${fmt(ovL.doa_acc_10deg, 1)}%</div><div class="sub">Acc @ 5°: ${fmt(ovL.doa_acc_5deg, 1)}%</div></div>
    <div class="stat-box"><div class="label">小夹角 (&lt;45°) SI-SDR</div><div class="val">${fmt(sp.lspex.angle_lt_45?.si_sdr, 2)} dB</div><div class="sub">vs MVDR ${fmt(sp.mask_mvdr.angle_lt_45?.si_sdr, 2)} dB</div></div>
  `;

  if (spatialBarChart) spatialBarChart.destroy();
  spatialBarChart = safeChart("spatialBarChart", {
    type: "bar",
    data: {
      labels: ["Overall (300)", "Angle ≥ 45°", "Angle < 45° (Hard)", "Same Gender (Hard)"],
      datasets: [
        {
          label: "Mask-MVDR (Baseline)",
          data: [ovM.si_sdr, sp.mask_mvdr.angle_ge_45?.si_sdr, sp.mask_mvdr.angle_lt_45?.si_sdr, sp.mask_mvdr.same_gender?.si_sdr],
          backgroundColor: "#94a3b8", borderRadius: 6,
        },
        {
          label: "L-SpEx (Ours: Localizer + DF_angle + DF_beam)",
          data: [ovL.si_sdr, sp.lspex.angle_ge_45?.si_sdr, sp.lspex.angle_lt_45?.si_sdr, sp.lspex.same_gender?.si_sdr],
          backgroundColor: "#ea580c", borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { position: "top" } },
      scales: { y: { title: { display: true, text: "SI-SDR (dB) ↑" } } },
    },
  });

  const cMap = [
    ["MIXTURE", "4-ch Mixture (ch0)"],
    ["mask_mvdr", "Mask-MVDR (Spatial Baseline)"],
    ["lspex", "L-SpEx (4-Mic Spatial)"],
    ["ch0_usef_front", "ch0 → USEF-TSE (No Spatial)"],
    ["ch0_usef_laura", "ch0 → USEF-Laura (No Spatial)"],
    ["lspex_usef_front", "L-SpEx → USEF-TSE (Cascade)"],
    ["lspex_usef_laura", "L-SpEx → USEF-Laura (Spatial+Gen)"],
  ];
  let thtml = `<table><thead><tr><th>系统</th><th>SI-SDR ↑</th><th>PESQ ↑</th><th>DNSMOS ↑</th><th>Spk Sim ↑</th><th>dWER ↓</th></tr></thead><tbody>`;
  cMap.forEach(([k, lbl]) => {
    const s = sp.cascade_60?.[k];
    if (!s) return;
    thtml += `<tr>
      <td>${lbl}</td>
      <td>${fmt(s.si_sdr, 2)}</td>
      <td>${fmt(s.pesq, 2)}</td>
      <td>${fmt(s.dnsmos_ovrl, 3)}</td>
      <td>${fmt(s.spk_sim, 3)}</td>
      <td>${s.dwer != null ? (s.dwer * 100).toFixed(1) + "%" : "—"}</td>
    </tr>`;
  });
  thtml += "</tbody></table>" + (hasRef ? '<p style="font-size:0.76rem;color:var(--text-muted);margin-top:8px;">* 编解码生成式模型（LauraTSE / USEF-Laura-TSE）不保留采样级相位对齐，依据综述表 IV 以 DNSMOS、PESQ、Spk Sim 与 dWER 评测。</p>' : "");
  document.getElementById("spatial-cascade-table").innerHTML = thtml;

  const dTabs = document.getElementById("spatial-demo-tabs");
  dTabs.innerHTML = "";
  sp.demos.forEach((d, idx) => {
    const btn = document.createElement("button");
    btn.className = `tab-btn spatial ${idx === 0 ? "active" : ""}`;
    btn.textContent = d.label;
    btn.onclick = () => {
      dTabs.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      renderSpatialDemo(d);
    };
    dTabs.appendChild(btn);
  });
  if (sp.demos.length) renderSpatialDemo(sp.demos[0]);
}

function renderSpatialDemo(d) {
  document.getElementById("room-info-badge").textContent = `Room ${d.room_x}×${d.room_y}m · RT60 ${d.rt60}s · Δθ=${d.angle_diff}°`;
  document.getElementById("doa-info-badge").textContent = `GT θ=${d.theta_target}° · Pred θ̂=${d.theta_pred}° (Err ${d.doa_err}°)`;
  drawRoomCanvas(d);
  drawPolarCanvas(d);

  const items = [
    { key: "mix", title: `4 麦混响混合 (ch0 · ${d.in_sisdr.toFixed(1)} dB)`, hl: false },
    { key: "enroll", title: "目标声纹注册语音 (Enrollment)", hl: false },
    { key: "target", title: "参考目标语音 (Reverb Target)", hl: false },
    { key: "mask_mvdr", title: `Mask-MVDR 基线 (${d.mask_mvdr_sisdr.toFixed(1)} dB)`, hl: false },
    { key: "lspex", title: `L-SpEx 空间提取 (${d.lspex_sisdr.toFixed(1)} dB)`, hl: true },
    { key: "lspex_usef_laura", title: "L-SpEx → USEF-Laura-TSE 级联", hl: true },
  ];
  const grid = document.getElementById("spatial-demo-players");
  grid.innerHTML = "";
  items.forEach(it => {
    if (!d.files[it.key]) return;
    const div = document.createElement("div");
    div.className = `audio-item ${it.hl ? "highlight-sp" : ""}`;
    div.innerHTML = `<div class="audio-title">${it.title}</div><audio controls preload="none" src="${d.files[it.key]}"></audio>`;
    grid.appendChild(div);
  });
}

function drawRoomCanvas(d) {
  const cv = document.getElementById("roomCanvas");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);

  const pad = 34;
  const scale = Math.min((W - 2 * pad) / d.room_x, (H - 2 * pad) / d.room_y);
  const ox = (W - d.room_x * scale) / 2;
  const oy = (H - d.room_y * scale) / 2;
  const toXY = (x, y) => [ox + x * scale, H - (oy + y * scale)];

  ctx.strokeStyle = "#334155"; ctx.lineWidth = 2;
  ctx.strokeRect(ox, oy, d.room_x * scale, d.room_y * scale);
  ctx.strokeStyle = "rgba(148,163,184,0.12)"; ctx.lineWidth = 1;
  for (let gx = 1; gx < d.room_x; gx++) {
    const [px] = toXY(gx, 0);
    ctx.beginPath(); ctx.moveTo(px, oy); ctx.lineTo(px, oy + d.room_y * scale); ctx.stroke();
  }
  for (let gy = 1; gy < d.room_y; gy++) {
    const [, py] = toXY(0, gy);
    ctx.beginPath(); ctx.moveTo(ox, py); ctx.lineTo(ox + d.room_x * scale, py); ctx.stroke();
  }

  const [ax, ay] = toXY(d.array_center[0], d.array_center[1]);
  const [tx, ty] = toXY(d.pos_target[0], d.pos_target[1]);
  const [ix, iy] = toXY(d.pos_interferer[0], d.pos_interferer[1]);

  const radPred = d.theta_pred * Math.PI / 180;
  const beamLen = 2.6 * scale;
  ctx.fillStyle = "rgba(234, 88, 12, 0.16)";
  ctx.beginPath();
  ctx.moveTo(ax, ay);
  ctx.arc(ax, ay, beamLen, -(radPred + 0.14), -(radPred - 0.14));
  ctx.closePath();
  ctx.fill();

  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = "#fb923c"; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(tx, ty); ctx.stroke();
  ctx.strokeStyle = "#60a5fa"; ctx.lineWidth = 1.6;
  ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(ix, iy); ctx.stroke();
  ctx.setLineDash([]);

  for (let m = 0; m < 4; m++) {
    const mx = ax + (m - 1.5) * 9;
    ctx.fillStyle = "#e2e8f0";
    ctx.beginPath(); ctx.arc(mx, ay, 3.5, 0, Math.PI * 2); ctx.fill();
  }
  ctx.fillStyle = "#94a3b8"; ctx.font = "11px sans-serif";
  ctx.fillText("4-Mic ULA", ax - 26, ay + 18);

  ctx.fillStyle = "#f97316";
  ctx.beginPath(); ctx.arc(tx, ty, 8, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = "#fff7ed"; ctx.font = "bold 12px sans-serif";
  ctx.fillText(`Target (${d.theta_target}°)`, tx + 11, ty + 4);

  ctx.fillStyle = "#3b82f6";
  ctx.beginPath(); ctx.arc(ix, iy, 7, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = "#dbeafe"; ctx.font = "12px sans-serif";
  ctx.fillText(`Interferer (${d.theta_interferer}°)`, ix + 11, iy + 4);
}

function drawPolarCanvas(d) {
  const cv = document.getElementById("polarCanvas");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);

  const cx = W / 2, cy = H - 36, R = Math.min(W * 0.41, H - 64);

  ctx.strokeStyle = "rgba(148,163,184,0.22)"; ctx.lineWidth = 1;
  [0.33, 0.66, 1.0].forEach(f => {
    ctx.beginPath(); ctx.arc(cx, cy, R * f, Math.PI, 0); ctx.stroke();
  });
  [0, 30, 60, 90, 120, 150, 180].forEach(deg => {
    const rad = deg * Math.PI / 180;
    const x = cx + R * Math.cos(rad), y = cy - R * Math.sin(rad);
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(x, y); ctx.stroke();
    ctx.fillStyle = "#94a3b8"; ctx.font = "11px sans-serif";
    ctx.fillText(`${deg}°`, cx + (R + 14) * Math.cos(rad) - 10, cy - (R + 12) * Math.sin(rad) + 4);
  });

  const probs = d.doa_probs || [];
  if (probs.length === 181) {
    const maxP = Math.max(...probs, 1e-4);
    ctx.fillStyle = "rgba(249, 115, 22, 0.35)";
    ctx.strokeStyle = "#fb923c"; ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.moveTo(cx, cy);
    for (let deg = 0; deg <= 180; deg++) {
      const rad = deg * Math.PI / 180;
      const r = (0.08 + 0.92 * (probs[deg] / maxP)) * R;
      ctx.lineTo(cx + r * Math.cos(rad), cy - r * Math.sin(rad));
    }
    ctx.closePath(); ctx.fill(); ctx.stroke();
  }

  const drawRay = (deg, color) => {
    const rad = deg * Math.PI / 180;
    ctx.strokeStyle = color; ctx.lineWidth = 2.4;
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + R * Math.cos(rad), cy - R * Math.sin(rad)); ctx.stroke();
  };
  drawRay(d.theta_interferer, "#60a5fa");
  drawRay(d.theta_target, "#22c55e");

  ctx.fillStyle = "#22c55e"; ctx.fillRect(14, 12, 10, 10);
  ctx.fillStyle = "#e2e8f0"; ctx.font = "11px sans-serif"; ctx.fillText(`GT Target (${d.theta_target}°)`, 28, 21);
  ctx.fillStyle = "#fb923c"; ctx.fillRect(14, 28, 10, 10);
  ctx.fillStyle = "#e2e8f0"; ctx.fillText(`L-SpEx Posterior (Peak ${d.theta_pred}°)`, 28, 37);
  ctx.fillStyle = "#60a5fa"; ctx.fillRect(14, 44, 10, 10);
  ctx.fillStyle = "#e2e8f0"; ctx.fillText(`Interferer (${d.theta_interferer}°)`, 28, 53);
}

/* ==================== TRACK C: NEURAL ==================== */
function renderNeuralSection(ne) {
  const ov = ne.metrics.overall;
  document.getElementById("neural-stat-row").innerHTML = `
    <div class="stat-box"><div class="label">AADNet 1s → 40s 准确率</div><div class="val">${ov.aadnet_acc["1"]}% → ${ov.aadnet_acc["40"]}%</div><div class="sub">严格 4-Fold 跨试次</div></div>
    <div class="stat-box"><div class="label">1s 原始 → HMM 稳态</div><div class="val">${ov.raw_1s_acc}% → ${ov.hmm_1s_acc}%</div><div class="sub">+${(ov.hmm_1s_acc - ov.raw_1s_acc).toFixed(1)}% 时序融合增益</div></div>
    <div class="stat-box"><div class="label">2s 原始 → HMM 稳态</div><div class="val">${ov.raw_2s_acc}% → ${ov.hmm_2s_acc}%</div><div class="sub">+${(ov.hmm_2s_acc - ov.raw_2s_acc).toFixed(1)}% 时序融合增益</div></div>
    <div class="stat-box"><div class="label">平均注意力切换检测</div><div class="val">${fmt(ov.mean_switch_delay_sec, 1)} s</div><div class="sub">准确率与响应速度权衡</div></div>
  `;

  const wLabels = ["1s", "2s", "5s", "10s", "20s", "40s"];
  const wKeys = ["1", "2", "5", "10", "20", "40"];
  if (neuralWindowChart) neuralWindowChart.destroy();
  neuralWindowChart = safeChart("neuralWindowChart", {
    type: "line",
    data: {
      labels: wLabels,
      datasets: [
        { label: "LSR (Ridge Baseline)", data: wKeys.map(k => ov.lsr_acc[k]), borderColor: "#64748b", backgroundColor: "rgba(100,116,139,0.1)", tension: 0.25, borderWidth: 2.5, pointRadius: 4 },
        { label: "AADNet (Siamese Pearson Corr)", data: wKeys.map(k => ov.aadnet_acc[k]), borderColor: "#7c3aed", backgroundColor: "rgba(124,58,237,0.12)", fill: true, tension: 0.25, borderWidth: 3, pointRadius: 5 },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { position: "top" } },
      scales: { y: { min: 45, max: 100, title: { display: true, text: "Cross-Trial AAD Accuracy (%)" } } },
    },
  });

  let shtml = `<table><thead><tr><th>受试者</th><th>AADNet 2s</th><th>AADNet 10s</th><th>AADNet 40s</th><th>1s Raw → HMM</th><th>切换延迟</th></tr></thead><tbody>`;
  ne.metrics.per_subject.forEach(s => {
    shtml += `<tr>
      <td>${s.subject}</td>
      <td>${s.aadnet_acc["2"]}%</td>
      <td>${s.aadnet_acc["10"]}%</td>
      <td class="best-val">${s.aadnet_acc["40"]}%</td>
      <td>${s.raw_1s_acc}% → <strong style="color:var(--neural)">${s.hmm_1s_acc}%</strong></td>
      <td>${fmt(s.mean_switch_delay_sec, 1, " s")}</td>
    </tr>`;
  });
  shtml += `<tr><td><strong>平均 (S1–S4)</strong></td><td><strong>${ov.aadnet_acc["2"]}%</strong></td><td><strong>${ov.aadnet_acc["10"]}%</strong></td><td class="best-val">${ov.aadnet_acc["40"]}%</td><td>${ov.raw_1s_acc}% → <strong style="color:var(--neural)">${ov.hmm_1s_acc}%</strong></td><td><strong>${fmt(ov.mean_switch_delay_sec, 1, " s")}</strong></td></tr>`;
  shtml += "</tbody></table>" + (hasRef ? '<p style="font-size:0.76rem;color:var(--text-muted);margin-top:8px;">* 编解码生成式模型（LauraTSE / USEF-Laura-TSE）不保留采样级相位对齐，依据综述表 IV 以 DNSMOS、PESQ、Spk Sim 与 dWER 评测。</p>' : "");
  document.getElementById("neural-subj-table").innerHTML = shtml;

  const sw = ne.switch_demo;
  document.getElementById("hmm-desc").innerHTML =
    `受试者 <strong>${sw.subject}</strong>（未见测试试次拼接，在 <strong>t = ${sw.switch_sec}s</strong> 处从说话人 1 切换至说话人 2）：原始 1s 逐窗准确率 <strong>${sw.raw_acc}%</strong> → 因果 HMM 后处理跃升至 <strong style="color:var(--neural)">${sw.hmm_acc}%</strong>（检测到切换延迟：<strong>${sw.detect_delay_sec ?? "—"} s</strong>）。`;

  const tLabels = sw.gt.map((_, i) => i);
  if (hmmSwitchChart) hmmSwitchChart.destroy();
  hmmSwitchChart = safeChart("hmmSwitchChart", {
    type: "line",
    data: {
      labels: tLabels,
      datasets: [
        { label: "Ground Truth Attention (0=Spk1, 1=Spk2)", data: sw.gt, borderColor: "#0f172a", borderDash: [6, 4], borderWidth: 2, pointRadius: 0, stepped: true },
        { label: "Raw 1s AADNet Prob P(Spk2)", data: sw.raw_p1, borderColor: "rgba(148,163,184,0.7)", backgroundColor: "rgba(148,163,184,0.18)", borderWidth: 1.3, pointRadius: 0, fill: true },
        { label: "Causal HMM Smoothed Prob P(Spk2)", data: sw.hmm_p1, borderColor: "#7c3aed", backgroundColor: "rgba(124,58,237,0.22)", borderWidth: 2.8, pointRadius: 0, fill: true },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { position: "top" } },
      scales: {
        x: { title: { display: true, text: "Time (seconds) — Attention Switch at t = 120 s" }, ticks: { maxTicksLimit: 13 } },
        y: { min: 0, max: 1.05, title: { display: true, text: "Probability of Attending Speaker 2" } },
      },
    },
  });

  drawEEGCanvas(ne.eeg_viz);

  const segTabs = document.getElementById("neural-seg-tabs");
  const segs = [
    ["segA_speaker1", "片段 A · 关注说话人 1 (t < 120s)"],
    ["segB_speaker2", "片段 B · 切换至说话人 2 (t > 120s)"],
  ];
  segTabs.innerHTML = "";
  segs.forEach(([key, label], idx) => {
    const btn = document.createElement("button");
    btn.className = `tab-btn neural ${idx === 0 ? "active" : ""}`;
    btn.textContent = label;
    btn.onclick = () => {
      segTabs.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      renderNeuralPlayers(ne, key);
    };
    segTabs.appendChild(btn);
  });
  renderNeuralPlayers(ne, "segA_speaker1");
}

function drawEEGCanvas(viz) {
  const cv = document.getElementById("eegCanvas");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);

  const nCh = viz.eeg.length;
  const rows = nCh + 2;
  const rowH = (H - 16) / rows;
  const x0 = 56, plotW = W - x0 - 12;

  const drawWave = (arr, rowIdx, color, label, ampScale = 0.28) => {
    const cy = 10 + (rowIdx + 0.5) * rowH;
    ctx.fillStyle = "#94a3b8"; ctx.font = "11px monospace";
    ctx.fillText(label, 6, cy + 4);
    ctx.strokeStyle = color; ctx.lineWidth = 1.4;
    ctx.beginPath();
    arr.forEach((v, i) => {
      const x = x0 + (i / (arr.length - 1)) * plotW;
      const y = cy - Math.max(-2.5, Math.min(2.5, v)) * rowH * ampScale;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };

  viz.eeg.forEach((ch, idx) => drawWave(ch, idx, "#a78bfa", viz.channel_names[idx], 0.24));
  drawWave(viz.env_attended, nCh, "#22c55e", "Att Env", 0.26);
  drawWave(viz.env_unattended, nCh + 1, "#64748b", "Unatt", 0.26);
}

function renderNeuralPlayers(ne, segKey) {
  const files = ne.files[segKey] || {};
  const info = ne.cascade_audio[segKey] || {};
  const items = [
    { key: "mix", title: `双人鸡尾酒会混合 (In ${fmt(info.in_sisdr, 1)} dB)`, hl: false },
    { key: "gt_attended", title: "真实关注目标语音 (Ground Truth)", hl: false },
    { key: "unattended", title: "未关注干扰说话人 (Unattended)", hl: false },
    { key: "usef_front", title: `脑电自注册 → USEF-TSE (${fmt(info.usef_front_sisdr, 1)} dB · MOS ${fmt(info.usef_front_dnsmos, 2)})`, hl: true },
    { key: "usef_laura", title: `脑电自注册 → USEF-Laura (DNSMOS ${fmt(info.usef_laura_dnsmos, 2)})`, hl: true },
  ];
  const grid = document.getElementById("neural-demo-players");
  grid.innerHTML = "";
  items.forEach(it => {
    if (!files[it.key]) return;
    const div = document.createElement("div");
    div.className = `audio-item ${it.hl ? "highlight-ne" : ""}`;
    div.innerHTML = `<div class="audio-title">${it.title}</div><audio controls preload="none" src="${files[it.key]}"></audio>`;
    grid.appendChild(div);
  });
}

init().catch(err => console.error("Failed to load demo bundle:", err));
