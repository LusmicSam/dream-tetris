"""Score trained dreamers on games they never saw. Usage: python -m dream.evaluate <run name> [...]

frames:   real play by all four kinds of player, kept in its natural mix; exact = all 200 cells right.
clears:   every line-clear frame found in 4 x 3M frames of real play (at most 3000 per size), no made-up boards.
survival: the dream feeds on its own output while the same key presses drive the real game; how many frames until
          the first wrong cell? Games stop at CAP frames, so "CAP" means "never went wrong while we watched".
"""
import json
import sys
import time

import mlx.core as mx
import numpy as np

from . import sim
from .export import load
from .train import exact

CAP, GAMES = 2000, 64  # games per kind of player
CACHE = sim.ROOT / "runs" / "testset.npz"


def testset():
    if CACHE.exists():
        return dict(np.load(CACHE))
    natural, clears, counts = [], {k: [] for k in range(2, 6)}, np.zeros((4, len(sim.CATS)), int)
    for p in range(4):
        for g in range(150):
            b, a, n, c = sim.play(sim.TEST | (1 << 40) | (p << 32) | g, p, 20_000)
            counts[p] += np.bincount(c, minlength=len(sim.CATS))
            pick = np.arange(g % 200, 20_000, 200)  # frames 200 apart: not near-copies of each other
            if g < 100:
                natural.append((b[pick], a[pick], n[pick], b[pick + 1], c[pick]))
            for k in clears:
                i = np.where(c == k)[0]
                clears[k].append((b[i], a[i], n[i], b[i + 1], c[i]))
    cat = lambda parts: [np.concatenate(v) for v in zip(*parts)]
    d = {f"nat_{k}": v for k, v in zip(("inp", "action", "next", "out", "cat"), cat(natural))}
    rng = np.random.default_rng(0)
    picked = []
    for k, parts in clears.items():
        v = cat(parts)
        j = rng.permutation(len(v[4]))[:3000]
        picked.append([x[j] for x in v])
    d |= {f"clr_{k}": v for k, v in zip(("inp", "action", "next", "out", "cat"), cat(picked))}
    plays = [sim.play(sim.TEST | (2 << 40) | (p << 32) | g, p, CAP) for p in range(4) for g in range(GAMES)]
    d |= dict(boards=np.stack([x[0] for x in plays]), acts=np.stack([x[1] for x in plays]),
              nexts=np.stack([x[2] for x in plays]), cats=np.stack([x[3] for x in plays]), play_counts=counts)
    np.savez_compressed(CACHE, **d)
    return d


def survival(model, t):
    """Frames each dream stays perfect, and the kind of frame it broke on (-1 = never)."""
    n = len(t["boards"])
    alive = np.arange(n)
    life, broke = np.full(n, CAP), np.full(n, -1)
    cells = t["boards"][:, 0]
    f = mx.compile(lambda x, a, k: model(x, a, k).argmax(-1).astype(mx.uint8))
    for s in range(CAP):
        # Batch sizes are powers of two, padded with copies of the first game: a new size at every death would make MLX
        # compile again and keep the old size's buffers.
        size = 1 << (len(alive) - 1).bit_length()
        pad = np.r_[np.arange(len(alive)), np.zeros(size - len(alive), int)]
        out = np.array(f(*(mx.array(v[pad]).astype(mx.int32) for v in (cells, t["acts"][alive, s], t["nexts"][alive, s]))))[:len(alive)]
        ok = (out == t["boards"][alive, s + 1]).all(1)
        dead = alive[~ok]
        life[dead], broke[dead] = s, t["cats"][dead, s]
        alive, cells = alive[ok], out[ok]
        if not len(alive):
            break
    return life, broke


def score(name, t):
    run = sim.ROOT / "runs" / name
    model, cfg = load(run)
    sub = lambda p: {k: t[f"{p}_{k}"] for k in ("inp", "action", "next", "out", "cat")}
    nat, clr = sub("nat"), sub("clr")
    t0 = time.time()
    ok, okc = exact(model, nat), exact(model, clr)
    # 128 games at a time: 256 took 4 GB with 8 loops
    parts = [survival(model, {k: t[k][i:i + 128] for k in ("boards", "acts", "nexts", "cats")}) for i in range(0, len(t["boards"]), 128)]
    life, broke = (np.concatenate(v) for v in zip(*parts))
    r = dict(name=name, model=cfg["model"], params=cfg["params"], seed=cfg["train"]["seed"], steps=cfg["train"]["steps"],
             train_seconds=cfg["seconds"], frames=len(ok), exact=float(ok.mean()),
             by_cat={c: [int(ok[nat["cat"] == k].sum()), int((nat["cat"] == k).sum())] for k, c in enumerate(sim.CATS)},
             clears={c: [int(okc[clr["cat"] == k].sum()), int((clr["cat"] == k).sum())] for k, c in enumerate(sim.CATS) if 2 <= k <= 5},
             life=life.tolist(), life_median={p: float(np.median(life[i * GAMES:(i + 1) * GAMES])) for i, p in enumerate(sim.POLICIES)},
             broke={c: int((broke == k).sum()) for k, c in enumerate(sim.CATS)}, never=int((broke < 0).sum()))
    (run / "eval.json").write_text(json.dumps(r))
    show = {k: v for k, v in r.items() if k not in ("life", "model")}
    print(json.dumps(show), f"median life {np.median(life):.0f}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    data = testset()
    for run in sys.argv[1:]:
        score(run, data)
        print(f"peak memory {mx.get_peak_memory() / 1e9:.1f} GB, cache {mx.get_cache_memory() / 1e9:.1f} GB", file=sys.stderr)
