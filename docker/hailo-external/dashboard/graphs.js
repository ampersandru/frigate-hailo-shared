const history = new Map();
const svgNS = "http://www.w3.org/2000/svg";
function svgNode(tag, attrs = {}, text) {
  const node = document.createElementNS(svgNS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}
function metric(label, key, value, unit) {
  const samples = history.get(key) ?? [];
  const numeric = typeof value === "number" && Number.isFinite(value);
  samples.push({time: Date.now(), value: numeric ? value : null});
  if (samples.length > 60) samples.shift();
  history.set(key, samples);
  const card = document.createElement("div"); card.className = "metric";
  const heading = document.createElement("h3"); heading.textContent = label;
  const current = document.createElement("p"); current.className = "reading";
  current.textContent = numeric ? `${value.toFixed(1)} ${unit}` : "Unavailable";
  const svg = svgNode("svg", {viewBox: "0 0 280 110", role: "img", "aria-label": `${label}, rolling history, last 60 samples`});
  const valid = samples.filter(s => s.value !== null);
  if (valid.length) {
    let minimum = Math.min(...valid.map(s => s.value)), maximum = Math.max(...valid.map(s => s.value));
    if (unit === "%") { minimum = 0; maximum = 100; }
    else { const margin = Math.max((maximum - minimum) * .15, maximum * .02, .1); minimum = Math.max(0, minimum - margin); maximum += margin; }
    const start = samples[0].time, span = Math.max(Date.now() - start, 2000);
    const x = s => 36 + (s.time - start) / span * 232;
    const y = s => 14 + (1 - (s.value - minimum) / (maximum - minimum)) * 65;
    for (const [position, text] of [[14, maximum.toFixed(1)], [79, minimum.toFixed(1)]]) {
      svg.append(svgNode("line", {x1:34,y1:position,x2:270,y2:position,class:"gridline"}));
      svg.append(svgNode("text", {x:0,y:position+3,class:"axis"}, text));
    }
    let segment = [];
    const draw = () => { if (segment.length) svg.append(svgNode("polyline", {points:segment.join(" "),class:"sparkline"})); segment = []; };
    for (const sample of samples) { if (sample.value === null) { draw(); continue; } segment.push(`${x(sample)},${y(sample)}`); }
    draw();
    for (const sample of valid) {
      const dot = svgNode("circle", {cx:x(sample),cy:y(sample),r:3,class:"sample"});
      dot.append(svgNode("title", {}, `${new Date(sample.time).toLocaleTimeString()}: ${sample.value.toFixed(2)} ${unit}`)); svg.append(dot);
    }
    svg.append(svgNode("text", {x:36,y:101,class:"axis"}, new Date(start).toLocaleTimeString()));
    svg.append(svgNode("text", {x:267,y:101,class:"axis","text-anchor":"end"}, "Now"));
  } else svg.append(svgNode("text", {x:140,y:55,class:"axis","text-anchor":"middle"}, "No available samples"));
  card.append(heading,current,svg); return card;
}
window.HailoGraphs = {metric, clear: () => history.clear()};
