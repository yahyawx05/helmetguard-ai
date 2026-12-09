"use strict";

const node = (id) => document.getElementById(id);
const states = {
  idle: "En attente", starting: "Chargement", running: "● LIVE",
  stopping: "Arrêt en cours", stopped: "Arrêtée", completed: "Terminée", error: "Erreur",
};
const activeStates = new Set(["starting", "running", "stopping"]);
const number = new Intl.NumberFormat("fr-FR", {maximumFractionDigits: 1});
const clock = new Intl.DateTimeFormat("fr-FR", {hour: "2-digit", minute: "2-digit", second: "2-digit"});
let socket;
let current;
let busy = false;
let modelPresent = false;
let availableModes = {};
let preferredMode = null;
const modeNames = {riders: "Détection des motards", hybrid: "Analyse hybride", helmet_regions: "Gros plans"};
const selectedMode = () => node("mode").value;
let cameraPresent = false;
let allHistory = false;
let videoPath = null;
let renderError = "";
let requestVersion = 0;
let historySession;

const value = (metric, unit = "") => metric == null ? "—" : number.format(metric) + unit;
const set = (id, content) => {
  const element = node(id);
  if (element.textContent !== content) element.textContent = content;
};

function updateControls() {
  const state = current?.state || "idle";
  const active = activeStates.has(state);
  node("file").disabled = active || busy;
  node("mode").disabled = active || busy;
  const ready = Boolean(availableModes[selectedMode()]);
  node("start").disabled = active || busy || !ready || !node("file").files.length;
  node("camera").hidden = !cameraPresent;
  node("camera").disabled = active || busy || !ready || selectedMode() !== "riders";
  node("stop").disabled = busy || !(state === "starting" || state === "running");
  node("reset").disabled = active || busy || state === "idle";
}

async function health() {
  try {
    const response = await fetch("/health");
    if (!response.ok) throw new Error("Serveur indisponible");
    const data = await response.json();
    modelPresent = data.model_present;
    cameraPresent = data.camera_configured;
    availableModes = data.modes || {[data.mode]: data.model_present};
    for (const option of node("mode").options) option.disabled = !availableModes[option.value];
    if (activeStates.has(current?.state) && current.mode) node("mode").value = current.mode;
    else if (!preferredMode || !availableModes[preferredMode]) node("mode").value = availableModes[data.mode] ? data.mode : (Object.keys(availableModes).find(key => availableModes[key]) || data.mode);
    else node("mode").value = preferredMode;
    showMode(current?.state !== "idle" && current?.session_id ? current.mode : selectedMode());
  } catch {
    modelPresent = false;
    availableModes = {};
    set("engine", "Serveur indisponible");
  }
  updateControls();
}

function showMode(mode) {
  const headOnly = mode === "helmet_regions";
  const hybrid = mode === "hybrid";
  set("engine", `${modeNames[mode] || "Mode"} · ${availableModes[mode] ? "modèles présents" : "indisponible"}`);
  set("count-label", headOnly ? "Zones de tête suivies" : "Motards suivis");
  set("mode-note", headOnly ? "Zones de tête uniquement : aucune alerte routière ni taux de conformité." : hybrid ? "Mode expérimental, plus lent : le bleu indique un contexte moto non vérifié." : "Dernier état confirmé des suivis ; alertes cumulées depuis le début de la session.");
  node("unverified-legend").hidden = !hybrid;
  node("unverified-note").hidden = !hybrid;
}

async function action(route, file) {
  busy = true;
  renderError = "";
  updateControls();
  showError();
  const options = {method: "POST"};
  if (file) {
    options.body = new FormData();
    options.body.append("file", file);
  }
  try {
    const query = route === "start" ? `?mode=${encodeURIComponent(selectedMode())}` : "";
    const response = await fetch(`/api/session/${route}${query}`, options);
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Requête invalide.");
    if (route === "start") {
      const snapshot = await fetch("/api/stats").then((result) => result.json());
      display(snapshot);
    } else {
      display(data);
    }
  } catch (error) {
    renderError = error.message;
    showError();
  } finally {
    busy = false;
    updateControls();
  }
}

function showError() {
  const error = renderError || current?.error || "";
  set("error", error);
  node("error").hidden = !error;
}

function display(snapshot) {
  if (current && snapshot.revision < current.revision) return;
  current = snapshot;
  const stats = snapshot.stats;
  const mode = snapshot.session_id ? snapshot.mode : selectedMode();
  if (activeStates.has(snapshot.state) && snapshot.mode) node("mode").value = snapshot.mode;
  showMode(mode);
  set("unverified-note", `Zones non vérifiées sur la dernière image : ${stats.unverified_heads || 0}`);
  node("state-badge").dataset.state = snapshot.state;
  set("state-badge", states[snapshot.state]);
  set("source-label", snapshot.source || "Source locale");
  for (const key of ["total", "helmet", "no_helmet", "unknown", "alerts"]) set(key, value(stats[key]));
  set("compliance_pct", value(stats.compliance_pct, " %"));
  set("fps", value(stats.fps, " FPS"));
  for (const key of ["inference_ms", "frame_publish_ms", "alert_display_ms"]) set(key, value(stats[key], " ms"));
  set("source_ms", stats.frames_processed ? value(stats.source_ms / 1000, " s") : "—");

  const streamActive = ["running", "stopping"].includes(snapshot.state);
  const path = snapshot.frame_available
    ? `/api/${streamActive ? "video" : "frame"}?session_id=${snapshot.session_id}` : null;
  if (path !== videoPath) {
    videoPath = path;
    if (path) node("video").src = path;
    else node("video").removeAttribute("src");
  }
  node("video").hidden = !path;
  node("empty-video").hidden = Boolean(path);
  const file = node("file").files[0];
  set("empty-title", snapshot.state === "starting" ? "Initialisation du moteur…" :
    snapshot.state === "error" ? "Vidéo indisponible" : file ? "Vidéo prête à analyser" : "Sélectionnez une vidéo");
  set("empty-detail", file?.name || "MP4, MOV, AVI, MKV, WebM ou OGV");

  const alert = snapshot.recent_events[0];
  const active = snapshot.awareness.active && Boolean(alert);
  node("awareness").dataset.alert = String(active);
  set("awareness-message", mode === "helmet_regions" ? "Analyse des têtes : aucune infraction déclarée." : active ? "Motard sans casque détecté." : "Portez votre casque à chaque trajet.");
  set("awareness-detail", mode === "helmet_regions" ? "Contexte routier non vérifié." : active ? "Portez votre casque, même pour un trajet court." : "Message de prévention routière");
  node("awareness-confidence").hidden = !active;
  set("awareness-confidence", active ? `Suivi #${alert.track_id} · confiance ${value(alert.confidence * 100, " %")}` : "");
  chartRing(stats);
  chartTrend();
  set("history-caption", allHistory || !snapshot.session_id ? "Sessions enregistrées sur ce serveur" : "Alertes de la session actuelle");
  if (!allHistory && snapshot.session_id) {
    historySession = snapshot.session_id;
    renderHistory(snapshot.recent_events);
  } else if (historySession !== (allHistory ? "all" : null)) {
    historySession = allHistory ? "all" : null;
    loadHistory();
  }
  updateControls();
  showError();
}

function chartRing(stats) {
  const colors = {helmet: "#52dfab", no_helmet: "#ff7682", unknown: "#ffb75c"};
  let end = 0;
  const segments = [];
  for (const key of Object.keys(colors)) {
    set(`share-${key}`, value(stats[key]));
    if (!stats.total || !stats[key]) continue;
    const start = end;
    end += 100 * stats[key] / stats.total;
    segments.push(`${colors[key]} ${start}% ${end}%`);
  }
  set("ring-total", value(stats.total));
  node("ring").style.background = segments.length ? `conic-gradient(${segments.join(",")})` : "";
  node("ring").setAttribute("aria-label", `${stats.helmet} avec casque, ${stats.no_helmet} sans casque, ${stats.unknown} indéterminés`);
}

function chartTrend() {
  const canvas = node("trend");
  const width = canvas.clientWidth;
  const height = 150;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const context = canvas.getContext("2d");
  context.scale(ratio, ratio);
  context.font = "11px system-ui";
  context.fillStyle = "#a6b6cc";
  const last = Math.floor((current?.stats.source_ms || 0) / 10000);
  const first = Math.max(0, last - 11);
  const values = Array.from({length: last - first + 1}, () => 0);
  for (const event of current?.recent_events || []) {
    const index = Math.floor(event.source_ms / 10000) - first;
    if (index >= 0 && index < values.length) values[index]++;
  }
  context.strokeStyle = "#30405a";
  context.beginPath();
  context.moveTo(10, height - 22);
  context.lineTo(width - 6, height - 22);
  context.stroke();
  const step = Math.max(1, (width - 18) / Math.max(5, values.length));
  const maximum = Math.max(1, ...values);
  values.forEach((count, index) => {
    const position = 10 + index * step;
    const bar = Math.min(32, step * .62);
    const barHeight = (height - 47) * count / maximum;
    context.fillStyle = "#ff7682";
    context.fillRect(position, height - 22 - barHeight, bar, barHeight);
    context.fillStyle = "#a6b6cc";
    if (step > 34 || index % 2 === 0) context.fillText(`${(first + index) * 10}s`, position, height - 6);
    if (count) context.fillText(String(count), position + 2, height - 27 - barHeight);
  });
  canvas.setAttribute("aria-label", values.map((count, i) => `${(first + i) * 10} secondes, ${count} alerte(s)`).join(" | "));
}

function renderHistory(events) {
  const tbody = node("event-list");
  if (!events.length) {
    const row = document.createElement("tr");
    const cell = row.insertCell();
    cell.colSpan = 4;
    cell.textContent = "Aucune alerte enregistrée.";
    tbody.replaceChildren(row);
    return;
  }
  const rows = events.slice(0, 30).map((event) => {
    const row = document.createElement("tr");
    const id = (allHistory || !current?.session_id) ? `${event.session_id.slice(0, 6)} · #${event.track_id}` : `#${event.track_id}`;
    for (const text of [clock.format(new Date(event.timestamp)), id, "Sans casque", value(event.confidence * 100, " %")]) {
      row.insertCell().textContent = text;
    }
    row.cells[2].className = "red";
    return row;
  });
  tbody.replaceChildren(...rows);
}

async function loadHistory() {
  const request = ++requestVersion;
  try {
    const response = await fetch("/api/events");
    if (!response.ok) throw new Error("Historique indisponible.");
    const data = await response.json();
    if (request === requestVersion && (allHistory || !current?.session_id)) renderHistory(data.events);
  } catch {
    if (request === requestVersion) set("history-caption", "Historique indisponible");
  }
}

function connect() {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  const connection = new WebSocket(`${scheme}://${location.host}/ws/live`);
  socket = connection;
  const seen = new Set();
  connection.onopen = () => {
    current = undefined;
    node("connection").dataset.connected = "true";
    set("connection", "● Connecté");
    health();
  };
  connection.onmessage = ({data}) => {
    const snapshot = JSON.parse(data);
    const hadNewEvents = snapshot.recent_events.some((event) => !seen.has(event.event_id));
    display(snapshot);
    if (allHistory && hadNewEvents) loadHistory();
    for (const event of snapshot.recent_events) {
      if (seen.has(event.event_id)) continue;
      seen.add(event.event_id);
      if (!snapshot.awareness.active) continue;
      requestAnimationFrame(() => requestAnimationFrame(() => {
        if (connection === socket && connection.readyState === WebSocket.OPEN) {
          connection.send(JSON.stringify({type: "event_displayed", event_id: event.event_id}));
        }
      }));
    }
  };
  connection.onclose = () => {
    node("connection").dataset.connected = "false";
    set("connection", "Reconnexion…");
    setTimeout(connect, 1000);
  };
}

node("mode").addEventListener("change", () => {
  preferredMode = selectedMode();
  if (!current?.session_id) showMode(preferredMode);
  updateControls();
});
node("file").addEventListener("change", () => {
  set("file-name", node("file").files[0]?.name || "Choisir une vidéo");
  if (current) display(current);
  updateControls();
});
node("start").addEventListener("click", () => action("start", node("file").files[0]));
node("camera").addEventListener("click", () => action("start"));
node("stop").addEventListener("click", () => action("stop"));
node("reset").addEventListener("click", () => action("reset"));
node("history-toggle").addEventListener("click", () => {
  allHistory = !allHistory;
  node("history-toggle").setAttribute("aria-pressed", String(allHistory));
  set("history-toggle", allHistory ? "Session actuelle" : "Toutes les sessions");
  set("history-caption", allHistory || !current?.session_id ? "Sessions enregistrées sur ce serveur" : "Alertes de la session actuelle");
  if (current) display(current);
});
window.addEventListener("resize", chartTrend);
set("connection", "Connexion…");
renderHistory([]);
chartTrend();
loadHistory();
health();
connect();
