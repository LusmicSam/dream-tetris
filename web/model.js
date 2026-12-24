// The dreamer in the browser. The maths is web/src/dreamer.c compiled to WebAssembly; this file loads weights into it.
const N = 200, STATES = 15;
const GLOBALS = ["cell.weight", "action.weight", "next.weight", "rowpos", "colpos", "norm.weight", "head.weight", "head.bias"];
const PER_BLOCK = ["n1.weight", "n2.weight", "n3.weight", "row.qkv.weight", "row.out.weight", "row.bias", "col.qkv.weight",
  "col.out.weight", "col.bias", "up.weight", "up.bias", "down.weight", "down.bias"];

export class Dreamer {
  /** wasm: a compiled WebAssembly.Module; manifest: {config, tensors: {name: [offset, length]}}; data: Float32Array */
  constructor(wasm, { config, tensors }, data) {
    const f = this.f = new WebAssembly.Instance(wasm).exports, buf = f.memory.buffer;
    this.config = config;
    if (data.length > f.capacity() || config.d > 64 || config.hidden > 256 || config.layers > 8) throw new Error("this network is too big for dreamer.wasm");
    new Float32Array(buf, f.weights_ptr(), data.length).set(data);
    const names = [...GLOBALS];
    for (let b = 0; b < config.layers; b++) names.push(...PER_BLOCK.map((n) => `blocks.${b}.${n}`));
    new Int32Array(buf, f.at_ptr(), names.length).set(names.map((n) => tensors[n][0]));
    this.cells = new Uint8Array(buf, f.cells_ptr(), N);
    this.logits = new Float32Array(buf, f.logits_ptr(), N * STATES); // raw scores of the last step
  }

  /** Board, key press, next piece -> the board the network imagines. */
  step(cells, action, next) {
    const { d, heads, hidden, loops, layers } = this.config;
    this.cells.set(cells);
    this.f.step(d, heads, hidden, loops, layers, action, next);
    return this.cells.slice();
  }
}

let wasm;
export async function loadDreamer(name) {
  const get = (url) => fetch(url).then((r) => { if (!r.ok) throw new Error(`${url}: ${r.status}`); return r; });
  wasm ??= get("dreamer.wasm").then((r) => r.arrayBuffer()).then((b) => WebAssembly.compile(b));
  const [mod, manifest, data] = await Promise.all([wasm, get(`data/${name}.json`).then((r) => r.json()), get(`data/${name}.bin`).then((r) => r.arrayBuffer())]);
  return new Dreamer(mod, manifest, new Float32Array(data));
}
