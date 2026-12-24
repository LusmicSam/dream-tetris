import { W, H, N, NOOP, LEFT, RIGHT, ROTATE, DROP, spawn, step, plan, autoplay } from "./sim.js";
import { loadDreamer } from "./model.js";
import { drawResults } from "./chart.js";

const $ = (id) => document.getElementById(id);
const COLOURS = ["", "#2fb5d2", "#e3b505", "#9a5fd0", "#4cae4f", "#e0555a", "#4773d9", "#ea8a35"]; // I O T S Z J L
const FALL_MS = 650, AI_MS = 110;
const KEYS = { ArrowLeft: LEFT, ArrowRight: RIGHT, ArrowUp: ROTATE, ArrowDown: NOOP, " ": DROP };

let model, real, dream, next, want, life, lines, broke, auto = false, paused = false, timer;

function board(canvas, cells, truth) {
  const k = Math.max(1, Math.round(devicePixelRatio)), s = 26, g = canvas.getContext("2d");
  if (canvas.width !== W * s * k) { canvas.width = W * s * k; canvas.height = H * s * k; }
  g.setTransform(k, 0, 0, k, 0, 0);
  g.clearRect(0, 0, W * s, H * s);
  g.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue("--grid");
  g.beginPath();
  for (let x = 1; x < W; x++) { g.moveTo(x * s, 0); g.lineTo(x * s, H * s); }
  for (let y = 1; y < H; y++) { g.moveTo(0, y * s); g.lineTo(W * s, y * s); }
  g.stroke();
  for (let i = 0; i < N; i++) if (cells[i]) square(g, (i % W) * s, Math.floor(i / W) * s, s, cells[i]);
  if (!truth) return;
  for (let i = 0; i < N; i++) if (cells[i] !== truth[i]) {
    const x = (i % W) * s, y = Math.floor(i / W) * s;
    g.save();
    g.shadowColor = "#ff2d2d"; g.shadowBlur = 14 * k;
    g.strokeStyle = "#ff3b3b"; g.lineWidth = 2.5; g.fillStyle = "#ff2d2d33";
    g.fillRect(x + 2, y + 2, s - 4, s - 4); g.strokeRect(x + 2, y + 2, s - 4, s - 4);
    g.restore();
  }
}
function square(g, x, y, s, v) { // falling pieces are solid with a bright edge, locked ones a little dimmer
  const falling = v >= 8;
  g.globalAlpha = falling ? 1 : 0.72;
  g.fillStyle = COLOURS[falling ? v - 7 : v];
  g.beginPath(); g.roundRect(x + 1, y + 1, s - 2, s - 2, 4); g.fill();
  if (falling) { g.strokeStyle = "#ffffffb0"; g.lineWidth = 1.5; g.beginPath(); g.roundRect(x + 2.5, y + 2.5, s - 5, s - 5, 3); g.stroke(); }
  g.globalAlpha = 1;
}
function preview() {
  const c = $("next"), k = Math.max(1, Math.round(devicePixelRatio)), g = c.getContext("2d"), s = 15, b = spawn(next);
  c.width = 104 * k; c.height = 60 * k; g.scale(k, k);
  b.forEach((v, i) => { if (v) square(g, ((i % W) - 3) * s, Math.floor(i / W) * s, s, v); });
}
function render() {
  const wrong = dream.reduce((n, v, i) => n + (v !== real[i]), 0);
  board($("real"), real); board($("dream"), dream, real);
  $("lines").textContent = `${lines} line${lines === 1 ? "" : "s"}`;
  $("wrong").textContent = `${wrong} wrong cell${wrong === 1 ? "" : "s"}`;
  $("wrong").className = wrong ? "bad" : "";
  $("life").textContent = `${life} frame${life === 1 ? "" : "s"}`;
  $("status").textContent = broke ? `First mistake: ${broke}.` : "No mistakes yet.";
}

function frame(action) {
  const r = step(real, action, next);
  dream = model.step(dream, action, next);
  real = r.cells; lines += r.lines;
  if (!broke) {
    if (dream.every((v, i) => v === real[i])) life++;
    else broke = r.over ? "when the game topped out" : r.lines ? `while clearing ${r.lines} line${r.lines > 1 ? "s" : ""}`
      : r.locked ? "when a piece landed" : "on a plain move";
  }
  if (r.locked) { next = Math.floor(Math.random() * 7); want = null; preview(); }
  render();
}
function tick() {
  if (!paused) {
    if (auto) { want ??= plan(real); frame(autoplay(real, want)); } else frame(NOOP);
  }
  schedule();
}
function schedule() { clearTimeout(timer); timer = setTimeout(tick, auto ? AI_MS : FALL_MS); }

function wake() { dream = real.slice(); life = 0; broke = null; render(); }
function newGame() {
  real = spawn(Math.floor(Math.random() * 7)); next = Math.floor(Math.random() * 7); lines = 0; want = null;
  preview(); wake(); schedule();
}
function setAuto(on) { auto = on; want = null; $("auto").textContent = on ? "Let me play" : "Let the AI play"; schedule(); }

addEventListener("keydown", (e) => {
  if (!(e.key in KEYS) || e.metaKey || e.ctrlKey || e.altKey || !model || e.target.tagName === "SELECT") return;
  e.preventDefault(); // also stops Space from pressing the focused button
  if (paused) return;
  if (auto) setAuto(false);
  frame(KEYS[e.key]);
  if (KEYS[e.key] === NOOP || KEYS[e.key] === DROP) schedule();
});
const on = (id, f) => $(id).addEventListener("click", (e) => { f(); e.currentTarget.blur(); });
on("auto", () => setAuto(!auto)); on("wake", wake); on("new", newGame);
on("pause", () => { paused = !paused; $("pause").textContent = paused ? "Resume" : "Pause"; });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => real && render());

const results = await fetch("data/results.json").then((r) => r.json());
for (const m of results.models) $("model").add(new Option(`${m.label}${m.key === results.best ? " (best)" : ""}`, m.key));
$("model").value = results.best;
$("model").addEventListener("change", async (e) => { model = await loadDreamer(e.target.value); wake(); e.target.blur(); });
model = await loadDreamer(results.best);
newGame();
drawResults(results);
globalThis.game = { get state() { return { real, dream, life, lines, broke, next, auto }; }, frame, wake }; // for tests
