#pragma once
#include <pgmspace.h>

static const char INDEX_HTML[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<title>Furuta Pendulum RL — WiFi Telemetry & Control</title>
<style>
  :root {
    --bg: #0b1120;
    --card: #111827;
    --card-border: #1f2937;
    --text: #f3f4f6;
    --muted: #9ca3af;
    --blue: #38bdf8;
    --green: #22c55e;
    --red: #ef4444;
    --amber: #f59e0b;
    --purple: #a78bfa;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
  body { background: var(--bg); color: var(--text); padding: 12px; max-width: 1200px; margin: 0 auto; }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; padding: 12px 16px; background: var(--card); border: 1px solid var(--card-border);
    border-radius: 12px; margin-bottom: 12px;
  }
  .title-wrap h1 { font-size: 1.05rem; font-weight: 700; letter-spacing: 0.2px; }
  .title-wrap p { font-size: 0.78rem; color: var(--muted); margin-top: 2px; }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .badge {
    font-size: 0.76rem; font-weight: 600; padding: 4px 10px; border-radius: 999px;
    background: #1e293b; color: var(--muted); border: 1px solid #334155;
  }
  .badge.ok { background: rgba(34,197,94,0.15); color: #4ade80; border-color: rgba(34,197,94,0.4); }
  .badge.run { background: rgba(56,189,248,0.15); color: #38bdf8; border-color: rgba(56,189,248,0.4); }
  .badge.err { background: rgba(239,68,68,0.18); color: #f87171; border-color: rgba(239,68,68,0.45); }
  .badge.warn { background: rgba(245,158,11,0.15); color: #fbbf24; border-color: rgba(245,158,11,0.4); }

  .grid-top { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 12px; }
  @media (max-width: 780px) { .grid-top { grid-template-columns: 1fr; } }

  .card {
    background: var(--card); border: 1px solid var(--card-border);
    border-radius: 12px; padding: 14px;
  }
  .card h2 {
    font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.6px;
    color: var(--muted); margin-bottom: 10px; display: flex; justify-content: space-between; align-items: center;
  }

  .btn-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .btn-row-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  button {
    border: none; border-radius: 10px; padding: 12px 10px; font-size: 0.9rem; font-weight: 700;
    cursor: pointer; color: #fff; transition: transform 0.06s ease, opacity 0.15s ease;
    touch-action: manipulation; user-select: none;
  }
  button:active { transform: scale(0.97); }
  .btn-start { background: #16a34a; }
  .btn-stop  { background: #dc2626; }
  .btn-zero  { background: #2563eb; }
  .btn-kick  { background: #d97706; padding: 14px 10px; font-size: 0.95rem; }
  .btn-sec   { background: #1f2937; border: 1px solid #374151; color: #e5e7eb; padding: 8px 10px; font-size: 0.8rem; }
  .btn-sec.active { background: #0284c7; border-color: #38bdf8; color: #fff; }

  .seg-group { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-bottom: 10px; }
  .slider-row {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    margin-top: 10px; font-size: 0.82rem; color: var(--muted);
  }
  .slider-row input[type="range"] { flex: 1; accent-color: var(--amber); }
  .slider-row span.val { min-width: 72px; text-align: right; color: var(--text); font-weight: 600; font-variant-numeric: tabular-nums; }

  .kpi-grid {
    display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin-bottom: 12px;
  }
  @media (max-width: 780px) { .kpi-grid { grid-template-columns: repeat(3, 1fr); } }
  .kpi {
    background: var(--card); border: 1px solid var(--card-border); border-radius: 10px;
    padding: 10px 12px;
  }
  .kpi .lbl { font-size: 0.72rem; color: var(--muted); }
  .kpi .num { font-size: 1.15rem; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }

  .charts { display: grid; grid-template-columns: 1fr; gap: 12px; }
  .chart-card { background: var(--card); border: 1px solid var(--card-border); border-radius: 12px; padding: 12px 14px; }
  .chart-hdr { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 6px; }
  .chart-title { font-size: 0.84rem; font-weight: 700; color: #e5e7eb; }
  .legend { display: flex; gap: 12px; font-size: 0.76rem; color: var(--muted); }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }
  canvas { width: 100%; height: 155px; display: block; background: #070d19; border-radius: 8px; border: 1px solid #1e293b; }

  .toolbar { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; align-items: center; justify-content: space-between; }
  .divider { height: 1px; background: var(--card-border); margin: 12px 0; }
</style>
</head>
<body>

<header>
  <div class="title-wrap">
    <h1>Furuta Pendulum — PPO + EKF Dashboard</h1>
    <p id="subInfo">ESP32 Dual-Core | 35 Hz Control | WebSocket Telemetry</p>
  </div>
  <div class="badges">
    <span id="wsBadge" class="badge err">WS: Đang kết nối...</span>
    <span id="stateBadge" class="badge">STATE: IDLE</span>
    <span id="distBadge" class="badge" style="display:none;">NHIỄU</span>
    <span id="inferBadge" class="badge">Infer: -- us</span>
  </div>
</header>

<div class="grid-top">
  <div class="card">
    <h2>Điều khiển hệ thống</h2>
    <div class="btn-row">
      <button class="btn-start" onclick="sendCmd('START')">▶ START RL</button>
      <button class="btn-stop"  onclick="sendCmd('STOP')">■ E-STOP</button>
      <button class="btn-zero"  onclick="sendCmd('ZERO')">⌖ ZERO ĐÁY</button>
    </div>
    <div class="divider"></div>
    <h2>Xoay tay đòn thủ công (chỉ khi IDLE)</h2>
    <div class="btn-row-2">
      <button class="btn-sec" onclick="sendCmd('JOG:-0.175')">↺ Quay Trái (-10°)</button>
      <button class="btn-sec" onclick="sendCmd('JOG:0.175')">Quay Phải (+10°) ↻</button>
    </div>
    <div class="toolbar">
      <div style="display:flex; gap:6px;">
        <button id="btnPause" class="btn-sec" onclick="togglePause()">⏸ Tạm dừng đồ thị</button>
        <button class="btn-sec" onclick="clearPlots()">🗑 Xóa đồ thị</button>
      </div>
      <button class="btn-sec" onclick="exportCSV()">⬇ Xuất CSV</button>
    </div>
  </div>

  <div class="card">
    <h2>
      <span>Tác động lực lên con lắc (Disturbance)</span>
      <span id="kickInfo" style="font-size:0.75rem; color:var(--amber); font-weight:600;">Mức: Vừa (0.28 rad)</span>
    </h2>
    <div class="seg-group">
      <button id="lvl1" class="btn-sec" onclick="setKickLevel(1)">Nhẹ</button>
      <button id="lvl2" class="btn-sec active" onclick="setKickLevel(2)">Vừa</button>
      <button id="lvl3" class="btn-sec" onclick="setKickLevel(3)">Mạnh</button>
    </div>
    <div class="btn-row-2">
      <button class="btn-kick" onclick="sendKick('L')">⬅ GIẬT TRÁI</button>
      <button class="btn-kick" onclick="sendKick('R')">GIẬT PHẢI ➡</button>
    </div>

    <div class="divider"></div>
    <h2>
      <span>Nhiễu sin liên tục (Test độ bền vững)</span>
      <button id="btnSine" class="btn-sec" onclick="toggleSine()">TẮT</button>
    </h2>
    <div class="slider-row">
      <span>Biên độ</span>
      <input id="sineAmp" type="range" min="0.02" max="0.25" step="0.01" value="0.08" oninput="updateSineUI()">
      <span id="sineAmpVal" class="val">0.08 rad</span>
    </div>
    <div class="slider-row">
      <span>Tần số</span>
      <input id="sineFreq" type="range" min="0.5" max="4.0" step="0.1" value="1.5" oninput="updateSineUI()">
      <span id="sineFreqVal" class="val">1.5 Hz</span>
    </div>
  </div>
</div>

<div class="kpi-grid">
  <div class="kpi"><div class="lbl">Góc thanh lắc θ (EKF)</div><div id="kTh" class="num" style="color:var(--blue)">0.0°</div></div>
  <div class="kpi"><div class="lbl">Vận tốc góc θ̇</div><div id="kPv" class="num" style="color:var(--purple)">0.0 rad/s</div></div>
  <div class="kpi"><div class="lbl">Góc tay đòn φ</div><div id="kArm" class="num" style="color:var(--green)">0.0°</div></div>
  <div class="kpi"><div class="lbl">RL Action</div><div id="kAct" class="num" style="color:var(--amber)">0.00</div></div>
  <div class="kpi"><div class="lbl">EKF Innovation</div><div id="kInn" class="num" style="color:#f472b6">0.00°</div></div>
</div>

<div class="charts">
  <div class="chart-card">
    <div class="chart-hdr">
      <span class="chart-title">1. Góc thanh lắc θ (0° = Đỉnh, ±180° = Đáy)</span>
      <div class="legend">
        <span><i class="dot" style="background:#38bdf8"></i>θ EKF (°)</span>
        <span><i class="dot" style="background:#64748b"></i>θ Raw AS5600 (°)</span>
      </div>
    </div>
    <canvas id="cTheta"></canvas>
  </div>

  <div class="chart-card">
    <div class="chart-hdr">
      <span class="chart-title">2. Góc tay đòn φ & Vận tốc góc thanh lắc θ̇</span>
      <div class="legend">
        <span><i class="dot" style="background:#22c55e"></i>Tay đòn φ (°) [±135°]</span>
        <span><i class="dot" style="background:#a78bfa"></i>θ̇ (rad/s × 4)</span>
      </div>
    </div>
    <canvas id="cArmVel"></canvas>
  </div>

  <div class="chart-card">
    <div class="chart-hdr">
      <span class="chart-title">3. Hành động điều khiển PPO & Sai số EKF Innovation</span>
      <div class="legend">
        <span><i class="dot" style="background:#f59e0b"></i>Action [-1, +1]</span>
        <span><i class="dot" style="background:#f472b6"></i>Innovation (° / 10)</span>
      </div>
    </div>
    <canvas id="cActInn"></canvas>
  </div>
</div>

<script>
const MAX_PTS = 240; // ~9.5s at 25 Hz
const buf = {
  t: [], arm: [], th: [], thRaw: [], pv: [], inn: [], act: []
};
let csvRows = ["t_ms,arm_deg,th_ekf_deg,th_raw_deg,pend_vel_rad_s,innov_deg,action,infer_us"];
let paused = false;
let kickLevel = 2;
const KICK_PRESETS = {
  1: { name: "Nhẹ (0.15 rad)",  mag: 0.15, ticks: 2 },
  2: { name: "Vừa (0.28 rad)",  mag: 0.28, ticks: 3 },
  3: { name: "Mạnh (0.42 rad)", mag: 0.42, ticks: 4 }
};
let sineOn = false;

let ws = null;
function connectWS() {
  const host = window.location.hostname || "192.168.4.1";
  const badge = document.getElementById("wsBadge");
  badge.textContent = "WS: Đang kết nối...";
  badge.className = "badge warn";
  ws = new WebSocket("ws://" + host + ":81/");
  ws.onopen = () => {
    badge.textContent = "WS: Đã kết nối (" + host + ")";
    badge.className = "badge ok";
  };
  ws.onclose = () => {
    badge.textContent = "WS: Mất kết nối — thử lại...";
    badge.className = "badge err";
    setTimeout(connectWS, 1500);
  };
  ws.onerror = () => { try { ws.close(); } catch(e){} };
  ws.onmessage = (ev) => {
    const p = ev.data.split(",");
    if (p.length < 10) return;
    const tMs   = +p[0];
    const arm   = +p[1];
    const th    = +p[2];
    const thRaw = +p[3];
    const pv    = +p[4];
    const inn   = +p[5];
    const act   = +p[6];
    const infUs = +p[7];
    const st    = +p[8];
    const dist  = +p[9];

    document.getElementById("kTh").textContent  = th.toFixed(1) + "°";
    document.getElementById("kPv").textContent  = pv.toFixed(1) + " rad/s";
    document.getElementById("kArm").textContent = arm.toFixed(1) + "°";
    document.getElementById("kAct").textContent = (act >= 0 ? "+" : "") + act.toFixed(2);
    document.getElementById("kInn").textContent = (inn >= 0 ? "+" : "") + inn.toFixed(2) + "°";
    document.getElementById("inferBadge").textContent = "Infer: " + infUs + " us";

    const stEl = document.getElementById("stateBadge");
    if (st === 1) { stEl.textContent = "STATE: RUNNING RL"; stEl.className = "badge run"; }
    else if (st === 2) { stEl.textContent = "STATE: LIMIT STOP (±132°)"; stEl.className = "badge err"; }
    else { stEl.textContent = "STATE: IDLE"; stEl.className = "badge"; }

    const dEl = document.getElementById("distBadge");
    if (dist === 1) { dEl.style.display = "inline-block"; dEl.textContent = "⚡ KICK"; dEl.className = "badge warn"; }
    else if (dist === 2) { dEl.style.display = "inline-block"; dEl.textContent = "〰 SINE"; dEl.className = "badge warn"; }
    else { dEl.style.display = "none"; }

    if (!paused) {
      buf.t.push(tMs); buf.arm.push(arm); buf.th.push(th);
      buf.thRaw.push(thRaw); buf.pv.push(pv); buf.inn.push(inn); buf.act.push(act);
      if (buf.t.length > MAX_PTS) {
        buf.t.shift(); buf.arm.shift(); buf.th.shift();
        buf.thRaw.shift(); buf.pv.shift(); buf.inn.shift(); buf.act.shift();
      }
      csvRows.push(`${tMs},${arm.toFixed(2)},${th.toFixed(2)},${thRaw.toFixed(2)},${pv.toFixed(3)},${inn.toFixed(3)},${act.toFixed(3)},${infUs}`);
      if (csvRows.length > 5000) csvRows.splice(1, 1);
    }
  };
}

function sendCmd(cmd) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(cmd);
}

function setKickLevel(lvl) {
  kickLevel = lvl;
  for (let i = 1; i <= 3; i++) {
    document.getElementById("lvl" + i).className = (i === lvl) ? "btn-sec active" : "btn-sec";
  }
  document.getElementById("kickInfo").textContent = "Mức: " + KICK_PRESETS[lvl].name;
}

function sendKick(dir) {
  const k = KICK_PRESETS[kickLevel];
  sendCmd(`KICK:${dir}:${k.mag}:${k.ticks}`);
}

function updateSineUI() {
  const amp = document.getElementById("sineAmp").value;
  const freq = document.getElementById("sineFreq").value;
  document.getElementById("sineAmpVal").textContent = (+amp).toFixed(2) + " rad";
  document.getElementById("sineFreqVal").textContent = (+freq).toFixed(1) + " Hz";
  if (sineOn) sendCmd(`SINE:1:${amp}:${freq}`);
}

function toggleSine() {
  sineOn = !sineOn;
  const btn = document.getElementById("btnSine");
  btn.textContent = sineOn ? "ĐANG BẬT" : "TẮT";
  btn.className = sineOn ? "btn-sec active" : "btn-sec";
  if (sineOn) updateSineUI();
  else sendCmd("SINE:0:0:0");
}

function togglePause() {
  paused = !paused;
  const btn = document.getElementById("btnPause");
  btn.textContent = paused ? "▶ Tiếp tục đồ thị" : "⏸ Tạm dừng đồ thị";
  btn.className = paused ? "btn-sec active" : "btn-sec";
}

function clearPlots() {
  buf.t.length = buf.arm.length = buf.th.length = buf.thRaw.length = buf.pv.length = buf.inn.length = buf.act.length = 0;
  csvRows = ["t_ms,arm_deg,th_ekf_deg,th_raw_deg,pend_vel_rad_s,innov_deg,action,infer_us"];
}

function exportCSV() {
  const blob = new Blob([csvRows.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = "furuta_telemetry.csv"; a.click();
  URL.revokeObjectURL(url);
}

function drawChart(canvasId, series, yMin, yMax, yTicks) {
  const c = document.getElementById(canvasId);
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = c.clientHeight;
  if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
    c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
  }
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const padL = 40, padR = 10, padT = 10, padB = 14;
  const pw = w - padL - padR, ph = h - padT - padB;
  const mapY = (v) => {
    const clamped = Math.max(yMin, Math.min(yMax, v));
    return padT + ph * (1 - (clamped - yMin) / (yMax - yMin));
  };

  ctx.strokeStyle = "#1e293b"; ctx.lineWidth = 1;
  ctx.fillStyle = "#64748b"; ctx.font = "11px system-ui"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (const tk of yTicks) {
    const y = mapY(tk);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillText(tk.toString(), padL - 6, y);
  }
  // Zero reference line
  const y0 = mapY(0);
  ctx.strokeStyle = "#334155"; ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.moveTo(padL, y0); ctx.lineTo(w - padR, y0); ctx.stroke();

  const n = buf.t.length;
  if (n < 2) return;
  for (const s of series) {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 1.8;
    ctx.setLineDash(s.dash || []);
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = padL + (i / (MAX_PTS - 1)) * pw;
      const y = mapY(s.data[i] * (s.scale || 1));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
  ctx.setLineDash([]);
}

function renderLoop() {
  drawChart("cTheta", [
    { data: buf.thRaw, color: "#64748b", width: 1.2, dash: [4, 3] },
    { data: buf.th,    color: "#38bdf8", width: 2.0 }
  ], -185, 185, [-180, -90, 0, 90, 180]);

  drawChart("cArmVel", [
    { data: buf.arm, color: "#22c55e", width: 2.0 },
    { data: buf.pv,  color: "#a78bfa", width: 1.6, scale: 4.0 }
  ], -140, 140, [-135, -70, 0, 70, 135]);

  drawChart("cActInn", [
    { data: buf.inn, color: "#f472b6", width: 1.5, scale: 0.1 },
    { data: buf.act, color: "#f59e0b", width: 2.0 }
  ], -1.1, 1.1, [-1, -0.5, 0, 0.5, 1]);

  requestAnimationFrame(renderLoop);
}

connectWS();
requestAnimationFrame(renderLoop);
</script>
</body>
</html>
)rawliteral";