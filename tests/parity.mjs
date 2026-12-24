// node tests/parity.mjs <dir from make_parity.py>: the browser's rules and model against C++ and Python.
import fs from "node:fs";
import { step } from "../web/sim.js";
import { Dreamer } from "../web/model.js";
const dir = process.argv[2], u8 = (f) => new Uint8Array(fs.readFileSync(`${dir}/${f}.bin`));
const { frames, last, models } = JSON.parse(fs.readFileSync(`${dir}/index.json`));
const [inp, out, action, next, cat] = ["inp", "out", "action", "next", "cat"].map(u8);
let bad = 0; const seen = {};
for (let i = 0; i < frames; i++) {
  const r = step(inp.subarray(i * 200, i * 200 + 200), action[i], next[i]);
  const c = r.over ? 6 : r.locked ? 1 + r.lines : 0;
  seen[c] = (seen[c] || 0) + 1;
  if (c !== (cat[i] > 6 ? 0 : cat[i]) || r.cells.some((v, k) => v !== out[i * 200 + k])) bad++;
}
console.log(`rules: ${frames} frames, ${bad} differ, by category ${JSON.stringify(seen)}`);
let fail = bad > 0;
const wasm = await WebAssembly.compile(fs.readFileSync(new URL("../web/dreamer.wasm", import.meta.url)));
for (const [name, k] of Object.entries(models)) {
  const buf = fs.readFileSync(new URL(`../web/data/${name}.bin`, import.meta.url));
  const m = new Dreamer(wasm, JSON.parse(fs.readFileSync(new URL(`../web/data/${name}.json`, import.meta.url))),
    new Float32Array(buf.buffer, buf.byteOffset, buf.length / 4));
  const lb = fs.readFileSync(`${dir}/${name}.logits.bin`), want = new Float32Array(lb.buffer, lb.byteOffset, lb.length / 4);
  let diff = 0, cells = 0, ms = 0;
  for (let i = 0; i < k; i++) {
    const j = frames - last + i, t = performance.now();
    m.step(inp.subarray(j * 200, j * 200 + 200), action[j], next[j]);
    ms += performance.now() - t;
    for (let c = 0; c < 200; c++) {
      let a = 0, b = 0;
      for (let s = 0; s < 15; s++) {
        const p = i * 3000 + c * 15;
        diff = Math.max(diff, Math.abs(m.logits[c * 15 + s] - want[p + s]));
        if (want[p + s] > want[p + b]) b = s;
        if (m.logits[c * 15 + s] > m.logits[c * 15 + a]) a = s;
      }
      cells += a !== b;
    }
  }
  console.log(`${name}: ${k} boards, ${cells} cells differ, largest logit difference ${diff.toExponential(1)}, ${(ms / k).toFixed(1)} ms per frame`);
  fail ||= cells > 0 || diff > 0.05;
}
process.exit(fail ? 1 : 0);
