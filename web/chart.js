// Survival chart: share of dreams still perfect after N frames, one stepped line per network, plus the numbers as a table.
const NS = "http://www.w3.org/2000/svg";
const el = (tag, attrs, parent, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return parent.appendChild(e);
};
const pct = (v, d = 1) => (v === 1 ? "100%" : `${(Math.floor(v * 100 * 10 ** d) / 10 ** d).toFixed(d)}%`); // never round up to 100
const colour = (m) => `var(--s-${m.key})`;

export function drawResults({ models, cap: limit, note }) {
  const longest = Math.max(...models.map((m) => m.life.at(-1))), cap = [100, 300, 1000, limit].find((v) => v >= longest); // where the chart ends
  document.getElementById("results").hidden = false;
  document.getElementById("chart-note").textContent = note;
  const w = 860, h = 300, L = 44, R = 12, T = 10, B = 40, x = (f) => L + (w - L - R) * Math.log10(Math.max(1, f)) / Math.log10(cap);
  const y = (v) => T + (h - T - B) * (1 - v);
  const box = document.getElementById("chart"), svg = el("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Share of dreams still perfect by frame" }, box);
  for (const v of [0, .25, .5, .75, 1]) {
    el("line", { x1: L, x2: w - R, y1: y(v), y2: y(v), stroke: "var(--line)" }, svg);
    el("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, svg, `${v * 100}%`);
  }
  for (const f of new Set([1, 3, 10, 30, 100, 300, 1000, cap].filter((v) => v <= cap))) el("text", { x: x(f), y: h - B + 18, "text-anchor": f === cap ? "end" : "middle" }, svg, f.toLocaleString("en"));
  el("text", { x: (L + w - R) / 2, y: h - 4, "text-anchor": "middle" }, svg, "frames since the dream started (log scale)");
  // life = frames survived, sorted; share alive after f frames = share of games with life >= f
  const alive = (m, f) => { let lo = 0, hi = m.life.length; while (lo < hi) { const c = (lo + hi) >> 1; if (m.life[c] >= f) hi = c; else lo = c + 1; } return 1 - lo / m.life.length; };
  for (const m of models) {
    let d = `M${x(1)},${y(alive(m, 1))}`;
    for (const f of [...new Set(m.life)].filter((v) => v >= 1 && v < cap)) d += `H${x(f + 1).toFixed(1)}V${y(alive(m, f + 1)).toFixed(1)}`;
    el("path", { d: `${d}H${x(cap)}`, fill: "none", stroke: colour(m), "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
  }
  document.getElementById("legend").innerHTML = models.map((m) => `<span><i style="border-color:${colour(m)}"></i>${m.label}</span>`).join("");

  const hair = el("line", { y1: T, y2: h - B, stroke: "var(--ink2)", visibility: "hidden" }, svg), tip = document.createElement("div");
  tip.className = "tip"; tip.hidden = true; box.append(tip);
  svg.addEventListener("pointermove", (e) => {
    const r = svg.getBoundingClientRect(), px = (e.clientX - r.left) * w / r.width;
    if (px < L || px > w - R) return hide();
    const f = Math.round(cap ** ((px - L) / (w - L - R)));
    hair.setAttribute("x1", x(f)); hair.setAttribute("x2", x(f)); hair.setAttribute("visibility", "visible");
    tip.innerHTML = `<b>Frame ${f.toLocaleString("en")}</b>` + models.map((m) => `<div><span><i style="border-color:${colour(m)}"></i>${m.label}</span><b>${pct(alive(m, f), 0)}</b></div>`).join("");
    tip.hidden = false;
    const at = x(f) * r.width / w;
    tip.style.left = `${at > r.width / 2 ? at - tip.offsetWidth - 12 : at + 12}px`; tip.style.top = "12px";
  });
  const hide = () => { hair.setAttribute("visibility", "hidden"); tip.hidden = true; };
  svg.addEventListener("pointerleave", hide);

  const head = ["Network", "Parameters", "Multiply-adds per frame", "Frames exactly right", "1-line clears", "2-line clears", "3-line clears", "4-line clears", "Frames survived (median)", "Longest dream"];
  document.getElementById("table").innerHTML = `<thead><tr>${head.map((t) => `<th>${t}</th>`).join("")}</tr></thead><tbody>` + models.map((m) =>
    `<tr><td>${m.label}</td><td>${m.params.toLocaleString("en")}</td><td>${Math.round(m.macs / 1e6)}M</td><td>${pct(m.exact, 2)}</td>${m.clears.map((v) => `<td>${pct(v)}</td>`).join("")}${[m.median, m.life.at(-1)].map((v) => `<td>${Math.round(v).toLocaleString("en")}${v >= limit ? "+" : ""}</td>`).join("")}</tr>`).join("") + "</tbody>";
}
