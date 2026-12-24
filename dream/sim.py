"""Python handle on the C++ rules (sim/sim.cpp), compiled on first use."""
import ctypes
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
W, H, N = 10, 20, 200
STATES = 15  # 0 empty, 1-7 locked, 8-14 falling
ACTIONS = ["noop", "left", "right", "rotate", "drop"]
NOOP, LEFT, RIGHT, ROTATE, DROP = range(5)
CATS = ["move", "lock", "clear1", "clear2", "clear3", "clear4", "over", "turn", "blocked"]
POLICIES = ["good", "sloppy", "random", "stacker"]

# Training and test games never share a seed: test seeds have the top bit set, training seeds never do.
TEST = 1 << 63


def _load():
    src, lib = ROOT / "sim/sim.cpp", ROOT / "build/libsim.dylib"
    if not lib.exists() or lib.stat().st_mtime < src.stat().st_mtime:
        lib.parent.mkdir(exist_ok=True)
        tmp = lib.with_suffix(f".{id(src)}.tmp")
        subprocess.run(["clang++", "-std=c++17", "-O3", "-Wall", "-shared", "-fPIC", "-o", tmp, src], check=True)
        tmp.replace(lib)
    c = ctypes.CDLL(str(lib))
    u8, i32, u64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64
    c.sim_step.argtypes = [u8, i32, i32, u8]
    c.sim_spawn.argtypes = [i32, u8]
    c.sim_paint.argtypes = [u8] + [i32] * 5
    c.sim_fits.argtypes = [u8] + [i32] * 4
    c.sim_play.argtypes = [u64, i32, i32, u8, u8, u8, u8]
    c.sim_batch.argtypes = [u64, u8, ctypes.c_int64, ctypes.c_double, u8, u8, u8, u8, u8]
    c.sim_batch.restype = ctypes.c_int64
    c.sim_steps.argtypes = [i32] + [u8] * 5
    c.sim_heuristic.argtypes = [i32, u8, u8]
    return c


C = _load()


def step(cells, action, nxt):
    """(next cells, category name)"""
    cells = np.ascontiguousarray(cells, np.uint8)
    out = np.empty(N, np.uint8)
    cat = C.sim_step(cells.ctypes.data, action, nxt, out.ctypes.data)
    if cat < 0:
        raise ValueError("no falling piece on the board")
    return out, CATS[cat]


def spawn(piece):
    out = np.empty(N, np.uint8)
    C.sim_spawn(piece, out.ctypes.data)
    return out


def play(seed, policy, frames):
    """boards (frames+1, 200), actions, nexts, cats of one long game (it restarts itself on game over)."""
    b = np.empty((frames + 1, N), np.uint8)
    a, n, c = (np.empty(frames, np.uint8) for _ in range(3))
    C.sim_play(seed, policy, frames, b.ctypes.data, a.ctypes.data, n.ctypes.data, c.ctypes.data)
    return b, a, n, c


def steps(cells, actions, nexts):
    """One frame of many real games: (next cells, category index or -1 where the board has no proper falling piece)."""
    cells, actions, nexts = (np.ascontiguousarray(v, np.uint8) for v in (cells, actions, nexts))
    out, cats = np.empty_like(cells), np.empty(len(cells), np.int8)
    C.sim_steps(len(cells), cells.ctypes.data, actions.ctypes.data, nexts.ctypes.data, out.ctypes.data, cats.ctypes.data)
    return out, cats


def heuristic(cells):
    cells = np.ascontiguousarray(cells, np.uint8)
    out = np.empty(len(cells), np.uint8)
    C.sim_heuristic(len(cells), cells.ctypes.data, out.ctypes.data)
    return out


def read_score(before, after):
    """What a viewer would count from two pictures: (lines cleared, topped out?). Exact in the real game (tested).

    A landing adds 4 locked cells and each full row takes 10 away, so 6, 16, 26 or 36 cells fewer mean 1-4 lines. The
    board emptying from a stack over 4 rows high, or losing more than four rows at once, means the game was lost.
    """
    lock = lambda c: (c > 0) & (c < 8)
    a, b = lock(before), lock(after)
    gone = a.sum(-1) - b.sum(-1)
    tall = a[..., : (H - 4) * W].any(-1)
    over = (gone > 36) | (tall & ~b.any(-1))
    return np.where(over, 0, np.maximum(0, (gone + 4) // 10)), over


def batch(seed, quota, min_frames=200_000, synth=0.25):
    """Examples with a fixed number per category: dict of inp, action, next, out, cat (shuffled)."""
    q = np.array([quota.get(c, 0) for c in CATS], np.int32)
    n = int(q.sum())
    inp, out = np.empty((n, N), np.uint8), np.empty((n, N), np.uint8)
    a, nx, c = (np.empty(n, np.uint8) for _ in range(3))
    if C.sim_batch(seed, q.ctypes.data, min_frames, synth, inp.ctypes.data, a.ctypes.data, nx.ctypes.data,
                   out.ctypes.data, c.ctypes.data) < 0:
        raise RuntimeError("could not fill the quota")
    p = np.random.default_rng(seed & (2**63 - 1)).permutation(n)
    return dict(inp=inp[p], action=a[p], next=nx[p], out=out[p], cat=c[p])


def show(cells):
    return "\n".join("".join(".1234567ABCDEFG"[v] for v in row) for row in np.reshape(cells, (H, W)))
