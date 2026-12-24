// The real rules, written again for the browser. tests/parity.mjs checks it frame by frame against sim/sim.cpp.
export const W = 10, H = 20, N = 200;
export const [NOOP, LEFT, RIGHT, ROTATE, DROP] = [0, 1, 2, 3, 4];
const SHAPES = ["..X...X...X...X.", ".XX..XX.........", ".X..XXX.........", ".XX.XX..........",
  "XX...XX.........", "X...XXX.........", "..X.XXX........."];
const NROT = [2, 1, 4, 2, 2, 4, 4];
const at = (x, y, r) => [y * 4 + x, 12 + y - x * 4, 15 - y * 4 - x, 3 - y + x * 4][r];
const PIECE = SHAPES.map((s) => [0, 1, 2, 3].map((r) => {
  const cells = [];
  for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) if (s[at(x, y, r)] === "X") cells.push([x, y]);
  return cells;
}));

const fits = (b, a) => PIECE[a.p][a.r].every(([cx, cy]) => {
  const x = a.x + cx, y = a.y + cy;
  return x >= 0 && x < W && y >= 0 && y < H && !b[y * W + x];
});
const paint = (b, a, base) => { for (const [cx, cy] of PIECE[a.p][a.r]) b[(a.y + cy) * W + a.x + cx] = base + a.p; };

/** Visible cells -> locked cells and the falling piece (null if the board has no proper piece on it). */
export function split(cells) {
  const locked = Uint8Array.from(cells, (v) => (v >= 8 ? 0 : v)), idx = [];
  cells.forEach((v, i) => { if (v >= 8) idx.push(i); });
  if (idx.length !== 4) return { locked, piece: null };
  const p = cells[idx[3]] - 8;
  for (let r = 0; r < NROT[p]; r++) {
    const s = PIECE[p][r], x = (idx[0] % W) - s[0][0], y = Math.floor(idx[0] / W) - s[0][1];
    if (s.every(([cx, cy], i) => idx[i] === (y + cy) * W + x + cx)) return { locked, piece: { p, r, x, y } };
  }
  return { locked, piece: null };
}

function clearLines(b) {
  const keep = [];
  for (let y = 0; y < H; y++) { const row = b.subarray(y * W, y * W + W); if (row.includes(0)) keep.push(row.slice()); }
  const lines = H - keep.length;
  b.fill(0);
  keep.forEach((row, i) => b.set(row, (lines + i) * W));
  return lines;
}

export function spawn(p) { const b = new Uint8Array(N); paint(b, { p, r: 0, x: 3, y: 0 }, 8); return b; }

/** One frame. Returns the next cells, and what happened: locked, lines cleared, game over. */
export function step(cells, action, next) {
  let { locked: b, piece: a } = split(cells), didLock = false, lines = 0, over = false;
  if (!a) throw new Error("no falling piece on the board");
  if (action === LEFT || action === RIGHT || action === ROTATE) {
    const t = { ...a, x: a.x + (action === RIGHT) - (action === LEFT), r: (a.r + (action === ROTATE)) % NROT[a.p] };
    if (fits(b, t)) a = t;
  } else {
    do {
      const t = { ...a, y: a.y + 1 };
      if (fits(b, t)) a = t; else didLock = true;
    } while (action === DROP && !didLock);
    if (didLock) {
      paint(b, a, 1);
      lines = clearLines(b);
      a = { p: next, r: 0, x: 3, y: 0 };
      if (!fits(b, a)) { b.fill(0); over = true; }
    }
  }
  paint(b, a, 8);
  return { cells: b, locked: didLock, lines, over };
}

/** The heuristic player from tetris/ai.cpp: where should the falling piece go? */
export function plan(cells) {
  const { locked, piece } = split(cells);
  let best = -Infinity, want = piece;
  for (let r = 0; r < NROT[piece.p]; r++) for (let x = -3; x < W; x++) {
    const t = { ...piece, r, x };
    if (!fits(locked, t)) continue;
    while (fits(locked, { ...t, y: t.y + 1 })) t.y++;
    const b = locked.slice();
    paint(b, t, 1);
    const lines = clearLines(b);
    let holes = 0, sum = 0, bump = 0, prev = 0;
    for (let c = 0; c < W; c++) {
      let h = 0;
      for (let y = 0; y < H; y++) if (b[y * W + c]) { if (!h) h = H - y; } else if (h) holes++;
      sum += h; if (c) bump += Math.abs(h - prev); prev = h;
    }
    const s = 0.760666 * lines - 0.35663 * holes - 0.510066 * sum - 0.184483 * bump;
    if (s > best) { best = s; want = { r, x }; }
  }
  return want;
}
export function autoplay(cells, want) {
  const { piece } = split(cells);
  return piece.r !== want.r ? ROTATE : piece.x > want.x ? LEFT : piece.x < want.x ? RIGHT : DROP;
}
