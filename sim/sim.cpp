// The real rules of Dream Tetris. One frame = step(cells, action, next) -> cells.
//
// A cell is 0 (empty), 1..7 (locked piece) or 8..14 (falling piece). The falling piece's position and
// rotation are read back from the cells, so the visible board plus the two inputs decide the next frame
// completely: there is no hidden state for a model to guess.
//
// Shapes, the box rotation and the placement score come from ~/work/personal/tetris (ai.cpp).
// Changes from it: I/S/Z have 2 rotations and O has 1 (the original's 4 look alike in pairs but rotate
// differently, which is hidden state), and a piece starts fully on the board.
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {
const int W = 10, H = 20, N = W * H;
const char* SHAPES[7] = {
    "..X...X...X...X.", ".XX..XX.........", ".X..XXX.........", ".XX.XX..........",
    "XX...XX.........", "X...XXX.........", "..X.XXX.........",
};
const int NROT[7] = {2, 1, 4, 2, 2, 4, 4};
enum { NOOP, LEFT, RIGHT, ROTATE, DROP };
// TURN: a rotation that worked. BLOCKED: left, right or rotate that changed nothing. MOVE: every other frame without a landing.
enum { MOVE, LOCK, CLEAR1, CLEAR2, CLEAR3, CLEAR4, OVER, TURN, BLOCKED, NCAT };
bool landed(int cat) { return cat >= LOCK && cat <= OVER; }

int rot(int x, int y, int r) {
    switch (r) {
        case 0: return y * 4 + x;
        case 1: return 12 + y - x * 4;
        case 2: return 15 - y * 4 - x;
        default: return 3 - y + x * 4;
    }
}
struct Cells4 { int x[4], y[4]; };
Cells4 PIECE[7][4];
struct Init {
    Init() {
        for (int p = 0; p < 7; p++)
            for (int r = 0; r < 4; r++) {
                int n = 0;
                for (int y = 0; y < 4; y++)
                    for (int x = 0; x < 4; x++)
                        if (SHAPES[p][rot(x, y, r)] == 'X') { PIECE[p][r].x[n] = x; PIECE[p][r].y[n] = y; n++; }
            }
    }
} init_;

typedef uint8_t Board[N];
struct Active { int p, r, x, y; };

bool fits(const Board b, const Active& a) {  // b holds locked cells only
    const Cells4& c = PIECE[a.p][a.r];
    for (int i = 0; i < 4; i++) {
        int x = a.x + c.x[i], y = a.y + c.y[i];
        if (x < 0 || x >= W || y < 0 || y >= H || b[y * W + x]) return false;
    }
    return true;
}
void paint(Board b, const Active& a, int base) {
    const Cells4& c = PIECE[a.p][a.r];
    for (int i = 0; i < 4; i++) b[(a.y + c.y[i]) * W + a.x + c.x[i]] = base + a.p;
}
// split the visible cells into locked cells and the falling piece
bool split(const uint8_t* cells, Board b, Active& a) {
    int idx[4], n = 0;
    for (int i = 0; i < N; i++) {
        b[i] = cells[i] >= 8 ? 0 : cells[i];
        if (cells[i] >= 8) { if (n == 4) return false; idx[n++] = i; a.p = cells[i] - 8; }
    }
    if (n != 4) return false;
    for (a.r = 0; a.r < NROT[a.p]; a.r++) {
        const Cells4& c = PIECE[a.p][a.r];
        a.x = idx[0] % W - c.x[0]; a.y = idx[0] / W - c.y[0];
        bool ok = true;
        for (int i = 1; i < 4; i++)
            ok &= idx[i] % W == a.x + c.x[i] && idx[i] / W == a.y + c.y[i];
        if (ok) return true;
    }
    return false;
}
int clear_lines(Board b) {
    int lines = 0, to = H - 1;
    for (int y = H - 1; y >= 0; y--) {
        bool full = true;
        for (int x = 0; x < W; x++) full &= b[y * W + x] != 0;
        if (full) { lines++; continue; }
        if (to != y) memcpy(b + to * W, b + y * W, W);
        to--;
    }
    for (; to >= 0; to--) memset(b + to * W, 0, W);
    return lines;
}
int step_(const uint8_t* cells, int action, int next, uint8_t* out) {
    Board b; Active a;
    if (!split(cells, b, a)) return -1;
    Active t = a;
    if (action == LEFT) t.x--;
    if (action == RIGHT) t.x++;
    if (action == ROTATE) t.r = (t.r + 1) % NROT[t.p];
    int cat = MOVE;
    if (action == LEFT || action == RIGHT || action == ROTATE) {
        cat = action == ROTATE ? TURN : MOVE;
        if (!fits(b, t) || (t.r == a.r && t.x == a.x)) cat = BLOCKED; else a = t;
    } else {
        bool lock = false;
        do { t = a; t.y++; if (fits(b, t)) a = t; else lock = true; } while (action == DROP && !lock);
        if (lock) {
            paint(b, a, 1);
            cat = LOCK + clear_lines(b);
            a = {next, 0, 3, 0};
            if (!fits(b, a)) { memset(b, 0, N); cat = OVER; }  // topped out: the next game starts at once
        }
    }
    memcpy(out, b, N);
    paint(out, a, 8);
    return cat;
}

// ---------------------------------------------------------------- players
struct Rng {
    uint64_t s;
    uint64_t next() { uint64_t z = (s += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
                      z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
    int below(int n) { return int((next() >> 33) % n); }
    double unit() { return (next() >> 11) * 0x1.0p-53; }
};
double score(const Board b, int lines) {  // ai.cpp's hand-set weights
    int prev = 0, holes = 0, agg = 0, bump = 0;
    for (int x = 0; x < W; x++) {
        int h = 0;
        for (int y = 0; y < H; y++)
            if (b[y * W + x]) { if (!h) h = H - y; } else if (h) holes++;
        agg += h;
        if (x) bump += abs(h - prev);
        prev = h;
    }
    return 0.760666 * lines - 0.35663 * holes - 0.510066 * agg - 0.184483 * bump;
}
enum { GOOD, SLOPPY, RANDOM, STACKER, NPOLICY };
struct Game {
    Rng g; int policy; double eps, pnoop; int well;
    uint8_t cells[N];
    bool planned = false; int wantR = 0, wantX = 0, tries = 0; bool soft = false;

    Game(uint64_t seed, int policy_) : g{seed} {
        policy = policy_ >= 0 ? policy_ : g.below(NPOLICY);
        eps = policy == SLOPPY ? 0.15 + 0.6 * g.unit() : 0;
        pnoop = g.below(2) ? 0.5 * g.unit() : 0;
        well = g.below(2) ? 9 : 0;
        memset(cells, 0, N);
        paint(cells, {g.below(7), 0, 3, 0}, 8);
    }
    void plan(const Board b, const Active& a) {
        planned = true; tries = 0; soft = g.unit() < 0.2;
        if (policy == SLOPPY && g.unit() < eps) { wantR = g.below(NROT[a.p]); wantX = g.below(W + 2) - 2; return; }
        double best = -1e18; wantR = 0; wantX = 3;
        for (int r = 0; r < NROT[a.p]; r++)
            for (int x = -3; x < W; x++) {
                Active t{a.p, r, x, a.y};
                if (!fits(b, t)) continue;
                do t.y++; while (fits(b, t));
                t.y--;
                Board c; memcpy(c, b, N); paint(c, t, 1);
                bool inwell = false;
                for (int y = 0; y < H; y++) inwell |= c[y * W + well] && !b[y * W + well];
                int lines = clear_lines(c);
                double s = score(c, lines);
                if (policy == STACKER) s += inwell ? (lines >= 3 ? 50 : t.y > 7 ? -8 : 0) : 0;
                if (s > best) { best = s; wantR = r; wantX = x; }
            }
    }
    int act() {
        if (policy == RANDOM) { int k = g.below(16); return k < 4 ? NOOP : k < 8 ? LEFT : k < 12 ? RIGHT : k < 14 ? ROTATE : DROP; }
        Board b; Active a; split(cells, b, a);
        if (!planned) plan(b, a);
        if (g.unit() < pnoop) return NOOP;
        if (tries++ < 14) {
            if (a.r != wantR) return ROTATE;
            if (a.x > wantX) return LEFT;
            if (a.x < wantX) return RIGHT;
        }
        return soft ? NOOP : DROP;
    }
};
// Boards where the falling piece will often complete 1-4 rows (training only; the label still comes from step_).
// Returns the key to press, or -1 if this try gave no usable board.
int setup_clear(Rng& g, uint8_t* cells) {
    Board b; memset(b, 0, N);
    Active a, t;
    auto brick = [&] { return uint8_t(1 + g.below(7)); };
    auto land = [&](Active q) { do q.y++; while (fits(b, q)); q.y--; return q; };
    if (g.below(4)) {
        // Packed, like good play: nearly full rows with one gap, mostly in the same column, few holes, a bumpy top.
        int well = g.below(2) ? 9 * g.below(2) : g.below(W), top = 3 + g.below(15), open = 1 + g.below(8);
        double stray = 0.4 * g.unit() * g.unit();
        for (int y = top; y < H; y++) {
            for (int x = 0; x < W; x++) b[y * W + x] = brick();
            int gap = y - top < open || g.unit() < 0.5 ? well : g.below(W);
            b[y * W + gap] = 0;
            for (int x = 0; x < W; x++) if (g.unit() < stray) b[y * W + x] = 0;
        }
        for (int x = 0, h = g.below(3); x < W; x++) {
            h += g.below(3) - 1; h = h < 0 ? 0 : h > 3 ? 3 : h;
            if (x != well) for (int k = 1; k <= h && top - k > 0; k++) b[(top - k) * W + x] = brick();
        }
        a.p = g.below(2) ? 0 : g.below(7); a.r = a.p ? g.below(NROT[a.p]) : g.below(8) == 0; a.y = 0;
        a.x = well - PIECE[a.p][a.r].x[g.below(4)];
        if (!fits(b, a)) return -1;
        t = land(a);
    } else {
        // Loose: random cells full of holes, then the rows the piece lands in are filled up around it.
        int top = 4 + g.below(14); double dens = 0.3 + 0.6 * g.unit();
        for (int y = top; y < H; y++) for (int x = 0; x < W; x++) if (g.unit() < dens) b[y * W + x] = brick();
        clear_lines(b);
        a.p = g.below(3) ? g.below(7) : 0; a.r = g.below(NROT[a.p]); a.x = g.below(W + 2) - 2; a.y = 0;
        if (!fits(b, a)) return -1;
        t = land(a);
        const Cells4& c = PIECE[t.p][t.r];
        for (int i = 0; i < 4; i++) {
            int y = t.y + c.y[i];
            if ((i && c.y[i] == c.y[i - 1]) || g.unit() < 0.15) continue;
            for (int x = 0; x < W; x++) {
                bool under = false;  // leave the piece's own columns open so that it can fall in
                for (int j = 0; j < 4; j++) under |= t.x + c.x[j] == x && y <= t.y + c.y[j];
                if (!under && !b[y * W + x]) b[y * W + x] = brick();
            }
        }
    }
    int key = g.below(8) ? DROP : g.below(5);
    if (g.below(5) == 0) { a.y = t.y; key = NOOP; }  // a soft landing
    else if (g.below(2)) a.y = g.below(t.y + 1);
    if (!fits(b, a)) return -1;
    memcpy(cells, b, N); paint(cells, a, 8);
    return key;
}
}  // namespace

extern "C" {
int sim_step(const uint8_t* cells, int action, int next, uint8_t* out) { return step_(cells, action, next, out); }

void sim_spawn(int piece, uint8_t* out) { memset(out, 0, N); paint(out, {piece, 0, 3, 0}, 8); }

// n games at once. cats[i] = -1 (and out = cells) when a board has no proper falling piece, which only a dream can draw.
void sim_steps(int n, const uint8_t* cells, const uint8_t* actions, const uint8_t* nexts, uint8_t* out, int8_t* cats) {
    for (int i = 0; i < n; i++) {
        cats[i] = step_(cells + i * N, actions[i], nexts[i], out + i * N);
        if (cats[i] < 0) memcpy(out + i * N, cells + i * N, N);
    }
}
// The key ai.cpp's player would press on each board, planned afresh from what is visible (noop if there is no proper piece).
void sim_heuristic(int n, const uint8_t* cells, uint8_t* actions) {
    for (int i = 0; i < n; i++) {
        Board b; Active a; Game g(0, GOOD);
        if (!split(cells + i * N, b, a)) { actions[i] = NOOP; continue; }
        g.plan(b, a);
        actions[i] = a.r != g.wantR ? ROTATE : a.x > g.wantX ? LEFT : a.x < g.wantX ? RIGHT : DROP;
    }
}

void sim_paint(uint8_t* cells, int p, int r, int x, int y, int base) { paint(cells, {p, r, x, y}, base); }
int sim_fits(const uint8_t* locked, int p, int r, int x, int y) { return fits(locked, {p, r, x, y}); }

// One long game: frames+1 boards, and the action, next piece and category of each frame.
void sim_play(uint64_t seed, int policy, int frames, uint8_t* boards, uint8_t* actions, uint8_t* nexts, uint8_t* cats) {
    Game g(seed, policy);
    memcpy(boards, g.cells, N);
    for (int t = 0; t < frames; t++) {
        int a = g.act(), nx = g.g.below(7);
        int cat = step_(g.cells, a, nx, boards + (t + 1) * N);
        memcpy(g.cells, boards + (t + 1) * N, N);
        if (landed(cat)) g.planned = false;
        actions[t] = a; nexts[t] = nx; cats[t] = cat;
    }
}

// quota[c] examples of each category c, an even sample (reservoir) of at least min_frames frames of play.
// synth = share of examples taken from setup_clear boards. Returns frames simulated.
int64_t sim_batch(uint64_t seed, const int* quota, int64_t min_frames, double synth, uint8_t* in, uint8_t* actions,
                  uint8_t* nexts, uint8_t* out, uint8_t* cats) {
    int start[NCAT + 1] = {0}; int64_t seen[NCAT] = {0};
    for (int c = 0; c < NCAT; c++) start[c + 1] = start[c] + quota[c];
    Rng g{seed};
    int64_t frames = 0;
    uint8_t res[N];
    auto offer = [&](const uint8_t* b, int a, int nx, int cat) {
        int64_t k = seen[cat]++;
        if (k >= quota[cat]) { k = int64_t(g.unit() * seen[cat]); if (k >= quota[cat]) return; }
        int i = start[cat] + int(k);
        memcpy(in + int64_t(i) * N, b, N); memcpy(out + int64_t(i) * N, res, N);
        actions[i] = a; nexts[i] = nx; cats[i] = cat;
    };
    for (;;) {
        bool full = frames >= min_frames;
        for (int c = 0; c < NCAT; c++) full &= seen[c] >= quota[c];
        if (full || frames > min_frames * 200) return full ? frames : -1;
        Game p(g.next(), -1);
        for (int t = 0; t < 400; t++, frames++) {
            int a = p.act(), nx = p.g.below(7), cat = step_(p.cells, a, nx, res);
            offer(p.cells, a, nx, cat);
            memcpy(p.cells, res, N);
            if (landed(cat)) p.planned = false;
        }
        uint8_t b[N];
        for (int i = 0; i < int(400 * synth); i++)
            if (int a = setup_clear(g, b); a >= 0) { int nx = g.below(7); offer(b, a, nx, step_(b, a, nx, res)); }
    }
}
}
