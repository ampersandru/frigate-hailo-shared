let token = "";
let connected = false;
let timer;
let generation = 0;
const el = (id) => document.getElementById(id);
function table(id, rows) {
  const body = el(id); body.replaceChildren();
  for (const values of rows) {
    const tr = document.createElement("tr");
    for (const value of values) { const td = document.createElement("td"); td.textContent = String(value ?? "Unavailable"); tr.append(td); }
    body.append(tr);
  }
}
async function poll(current) {
  try {
    const response = await fetch("/api/status", {headers: {Authorization: `Bearer ${token}`}, signal: AbortSignal.timeout(5000), cache: "no-store"});
    if (!response.ok) throw new Error(response.status === 401 ? "Invalid token" : "Service unavailable");
    const data = await response.json();
    if (current !== generation) return;
    el("status").textContent = `Updated ${new Date().toLocaleTimeString()} · Daemon PID: ${data.daemon?.pid ?? "Unavailable"} · Uptime: ${Math.floor(data.uptime_s)}s`;
    const daemon = data.daemon;
    el("summary").replaceChildren();
    const metric = window.HailoGraphs.metric;
    el("summary").append(
      metric("Service CPU", "daemon-cpu", daemon?.cpu_percent, "%"),
      metric("Service memory (RSS)", "daemon-rss", daemon ? daemon.rss_bytes / 1048576 : null, "MiB"),
      metric("Host CPU", "host-cpu", data.host_cpu_percent, "%"),
      metric("Host memory", "host-memory", data.host_memory.percent, "%"),
    );
    el("sensor-charts").replaceChildren(
      metric("Chip temperature", "temperature", data.sensors.available ? data.sensors.temperature_c : null, "°C"),
      metric("Second chip sensor", "temperature-2", data.sensors.available ? data.sensors.temperature_2_c : null, "°C"),
      metric("Core-rail power", "power", data.sensors.available ? data.sensors.core_power_w : null, "W"),
    );
    el("device").textContent = `HailoRT: ${data.versions?.hailort ?? "Unavailable"} · Driver: ${data.versions?.driver ?? "Unavailable"}\n` + (data.sensors.available ? `Chip temperature: ${data.sensors.temperature_c} °C\nSecond sensor: ${data.sensors.temperature_2_c} °C\nCore power: Unavailable\nSample: ${new Date(data.sensors.sampled_at * 1000).toLocaleTimeString()}\n${data.sensors.identity}` : "Sensors unavailable: " + data.sensors.reason);
    el("vendor").textContent = `Daemon keepalive patch: ${data.vendor?.keepalive_patch === null ? "None (upstream)" : data.vendor?.keepalive_patch ?? "Unknown"} · Upstream revision: ${data.vendor?.upstream_revision ?? "Unknown"}`;
    table("recoveries", (data.recoveries ?? []).map(c => [c.service, `${c.model} (${c.details.model_kind})`, c.stale ? `${c.details.state} (no recent telemetry)` : c.details.state, c.details.starts, c.details.retry_at ? new Date(c.details.retry_at * 1000).toLocaleTimeString() : null, c.details.recent_failures.map(f => `${new Date(f.timestamp * 1000).toLocaleTimeString()}: ${f.reason}`).join("; ")]));
    table("clients", data.clients.map(c => [c.service, `${c.model} (${c.kind})`, c.pid, c.stale ? "No recent telemetry" : c.loaded ? "Configured" : "Closed", c.completed, Number.isFinite(c.average_call_ms) ? `${c.average_call_ms.toFixed(2)} ms` : null, c.errors]));
    table("calls", data.recent_calls.map(c => [new Date(c.timestamp * 1000).toLocaleTimeString(), c.service, `${c.model} (${c.kind})`, c.async_mode === true ? `Async · limit ${c.batch_limit ?? "unknown"}; actual batch unknown` : c.async_mode === false ? "Serial" : "Not reported", c.in_flight_at_submit, `${c.duration_ms.toFixed(2)} ms`, c.success ? "Completed" : "Failed"]));
    el("coverage").textContent = data.coverage;
  } catch (error) { if (current === generation) el("status").textContent = error.message; }
  finally { if (current === generation && connected) timer = setTimeout(() => poll(current), 2000); }
}
el("login").addEventListener("submit", (event) => { event.preventDefault(); clearTimeout(timer); connected = true; window.HailoGraphs.clear(); token = el("token").value; el("token").value = ""; poll(++generation); });
el("logout").addEventListener("click", () => { token = ""; connected = false; ++generation; clearTimeout(timer); el("status").textContent = "Disconnected"; el("summary").replaceChildren(); el("device").textContent = "Unavailable"; el("sensor-charts").replaceChildren(); window.HailoGraphs.clear(); table("clients", []); table("recoveries", []); table("calls", []); });

fetch("/api/auth", {cache: "no-store"}).then(response => {
  if (!response.ok) throw new Error("Cannot read dashboard authentication mode");
  return response.json();
}).then(auth => {
  if (!auth.authentication_required) {
    el("auth-notice").hidden = false;
    el("token").required = false;
    el("login").hidden = true;
    connected = true;
    poll(++generation);
  }
}).catch(error => { el("status").textContent = error.message; });
