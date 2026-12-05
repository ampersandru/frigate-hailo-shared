let token = "";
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
    el("status").textContent = `Updated ${new Date().toLocaleTimeString()}`;
    const daemon = data.daemon;
    el("summary").replaceChildren();
    for (const value of [`Daemon PID: ${daemon?.pid ?? "Unavailable"}`, `Daemon CPU: ${daemon ? daemon.cpu_percent.toFixed(1) + "%" : "Unavailable"}`, `Daemon RSS: ${daemon ? (daemon.rss_bytes / 1048576).toFixed(1) + " MiB" : "Unavailable"}`, `Host CPU: ${data.host_cpu_percent}%`, `Host memory: ${data.host_memory.percent}%`, `Uptime: ${Math.floor(data.uptime_s)}s`]) {
      const card = document.createElement("div"); card.textContent = value; el("summary").append(card);
    }
    el("device").textContent = data.sensors.available ? `Chip temperature: ${data.sensors.temperature_c} °C\nSecond sensor: ${data.sensors.temperature_2_c} °C\nCore power: Unavailable\nSample: ${new Date(data.sensors.sampled_at * 1000).toLocaleTimeString()}\n${data.sensors.identity}` : "Sensors unavailable: " + data.sensors.reason;
    table("clients", data.clients.map(c => [c.service, `${c.model} (${c.kind})`, c.pid, c.stale ? "No recent telemetry" : c.loaded ? "Configured" : "Closed", c.completed, c.errors]));
    table("calls", data.recent_calls.map(c => [new Date(c.timestamp * 1000).toLocaleTimeString(), c.service, `${c.model} (${c.kind})`, `${c.duration_ms.toFixed(2)} ms`, c.success ? "Completed" : "Failed"]));
    el("coverage").textContent = data.coverage;
  } catch (error) { if (current === generation) el("status").textContent = error.message; }
  finally { if (current === generation && token) timer = setTimeout(() => poll(current), 2000); }
}
el("login").addEventListener("submit", (event) => { event.preventDefault(); clearTimeout(timer); token = el("token").value; el("token").value = ""; poll(++generation); });
el("logout").addEventListener("click", () => { token = ""; ++generation; clearTimeout(timer); el("status").textContent = "Disconnected"; el("summary").replaceChildren(); el("device").textContent = "Unavailable"; table("clients", []); table("calls", []); });
