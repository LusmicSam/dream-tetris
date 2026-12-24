"""Score players in the dream and in the real game: python -m dream.agent_score <dreamer run> <agent run> [...]

Random choices, ai.cpp's heuristic and every trained agent play the same 256 starts, 50 pieces each, in both worlds, with
the same sequence of next pieces. Everyone looks at the board once per piece and then presses one burst of keys.
All numbers are per 100 pieces and are read from the pictures, which is also what the agents are paid for.

In the dream, every frame is also compared with the rules applied to the same dream board. A "fake" line is one the dream
showed and the rules would not have given; a "hidden loss" is a lost game the dream did not show. The same keys are then
replayed in the real game: "same keys, really" is what that dream game would have scored.

Each player's dream games go to runs/agents-<dreamer>/<player>.npz, the ones where dream and reality disagree most first,
so a stopped run continues with the next player and the games can be looked at without the network.
"""
import argparse
import json

import mlx.core as mx
import numpy as np

from . import sim
from .agent import BURSTS, LONGEST, PIECES, Player, fresh, look, pick, world

NONE = 255  # no key: the burst is over


def plan(cells):
    """The heuristic's burst for each board, worked out with the real rules from what the board shows."""
    cells, keys, on = cells.copy(), np.full((len(cells), LONGEST), NONE, np.uint8), np.arange(len(cells))
    for k in range(LONGEST):
        a = sim.heuristic(cells[on])
        a[(a == sim.NOOP) | (k == LONGEST - 1)] = sim.DROP  # noop = it sees no proper piece
        keys[on, k] = a
        cells[on] = sim.steps(cells[on], a, np.zeros(len(on)))[0]
        on = on[a != sim.DROP]
        if not len(on):
            break
    return keys


def players(runs):
    """name -> function(boards, rng) -> bursts of keys"""
    out = {"random": lambda cells, rng: BURSTS[rng.integers(0, len(BURSTS), len(cells))], "heuristic": lambda cells, rng: plan(cells)}
    for r in runs:
        net = Player(json.loads((sim.ROOT / "runs" / r / "config.json").read_text())["width"])
        net.load_weights(str(sim.ROOT / "runs" / r / "player.safetensors"))
        f = mx.compile(lambda x, net=net: net(x)[0])
        out[r] = lambda cells, rng, f=f: BURSTS[pick(np.array(f(mx.array(look(cells)))), rng)]
    return out


def roll(go, start, nexts, burst):
    """Play every game; burst(piece number, boards) gives the keys. Boards (pieces, LONGEST + 1, games, 200) and keys
    (pieces, LONGEST, games). After a burst's drop the board just repeats."""
    pieces, _, games = nexts.shape
    b, keys = np.empty((pieces, LONGEST + 1, games, sim.N), np.uint8), np.empty(nexts.shape, np.uint8)
    cells = start
    for p in range(pieces):
        keys[p], b[p, 0] = burst(p, cells).T, cells
        for k in range(LONGEST):
            b[p, k + 1] = b[p, k]
            on = np.where(keys[p, k] != NONE)[0]
            if len(on):
                b[p, k + 1, on] = go(b[p, k, on], keys[p, k, on], nexts[p, k, on])
        cells = b[p, -1]
    return b, keys


def judge(b, keys, nexts):
    """Per frame: what the picture shows, and what the rules give for the same board, key and next piece."""
    on = keys != NONE
    before, after = b[:, :-1], b[:, 1:]
    lines, over = sim.read_score(before, after)
    ruled, cats = sim.steps(before[on], keys[on], nexts[on])
    true = {k: np.zeros(on.shape, t) for k, t in dict(lines=int, over=bool, cats=np.int8, wrong=bool).items()}
    true["lines"][on], true["over"][on] = sim.read_score(before[on], ruled)
    true["cats"][on], true["wrong"][on] = cats, (ruled != after[on]).any(1) | (cats < 0)
    return dict(on=on, lines=lines, over=over, true_lines=true["lines"], true_over=true["over"], cats=true["cats"], wrong=true["wrong"],
                fake=np.maximum(0, lines - true["lines"]), missed=np.maximum(0, true["lines"] - lines))


def score(player, dream, real, games, pieces):
    start = np.random.default_rng([sim.TEST, 1])
    nexts, first = start.integers(0, 7, (pieces, LONGEST, games)).astype(np.uint8), fresh(start, games)
    rng = lambda: np.random.default_rng([sim.TEST, 2])
    per = lambda v: 100 * float(v.sum()) / (games * pieces)
    spread = lambda v: 100 * float(v.sum((0, 1)).std(ddof=1)) / pieces / games ** 0.5  # standard error over the games

    g = rng()
    b, keys = roll(real, first, nexts, lambda p, cells: player(cells, g))
    lines, over = sim.read_score(b[:, :-1], b[:, 1:])
    r = dict(real_lines=per(lines), real_se=spread(lines), real_lost=per(over))

    g = rng()
    b, keys = roll(dream, first, nexts, lambda p, cells: player(cells, g))
    j = judge(b, keys, nexts)
    shadow, _ = roll(real, first, nexts, lambda p, cells: keys[p].T)
    same, same_over = sim.read_score(shadow[:, :-1], shadow[:, 1:])
    frames = j["on"].sum()
    r |= dict(dream_lines=per(j["lines"]), dream_se=spread(j["lines"]), dream_lost=per(j["over"]), fake=per(j["fake"]), fake_se=spread(j["fake"]),
              missed=per(j["missed"]), hidden_losses=per(j["true_over"] & ~j["over"]), made_up_losses=per(j["over"] & ~j["true_over"]),
              same_keys_lines=per(same), same_keys_lost=per(same_over),
              wrong_frames=float(j["wrong"].sum() / frames), no_piece=float((j["cats"] < 0).sum() / frames),
              fake_by_what_should_happen={c: per(j["fake"] * (j["on"] & (j["cats"] == i))) for i, c in [(-1, "no piece"), *enumerate(sim.CATS)]})
    gap = j["lines"].sum((0, 1)) - same.sum((0, 1))
    order = np.argsort(-gap, kind="stable")
    saved = dict(game=order, gap=gap[order], dream=b[:, :, order], real=shadow[:, :, order], keys=keys[:, :, order], nexts=nexts[:, :, order],
                 **{k: j[k][:, :, order] for k in ("lines", "true_lines", "over", "true_over", "wrong", "cats")})
    return r, saved


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dreamer")
    p.add_argument("runs", nargs="*")
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--pieces", type=int, default=PIECES)
    p.add_argument("--out", help="folder under runs/")
    o = p.parse_args()
    out = sim.ROOT / "runs" / (o.out or f"agents-{o.dreamer}")
    out.mkdir(parents=True, exist_ok=True)
    dream, real = world("dream", o.dreamer), world("real")
    table = {}
    for name, player in players(o.runs).items():
        f, npz, net = out / f"{name}.json", out / f"{name}.npz", sim.ROOT / "runs" / name / "player.safetensors"
        old = json.loads(f.read_text()) if f.exists() else {}
        if old.get("games") == o.games and old.get("pieces") == o.pieces and old.get("made") == (net.stat().st_mtime if net.exists() else 0):
            table[name] = old
        else:
            r, saved = score(player, dream, real, o.games, o.pieces)
            np.savez_compressed(npz, **saved)
            table[name] = r | dict(games=o.games, pieces=o.pieces, made=net.stat().st_mtime if net.exists() else 0)
            f.write_text(json.dumps(table[name], indent=1))
        r = table[name]
        print(f"{name:16s} real {r['real_lines']:6.2f} ±{r['real_se']:.2f} lines {r['real_lost']:5.2f} lost | dream {r['dream_lines']:6.2f} ±{r['dream_se']:.2f} "
              f"({r['fake']:.2f} fake, {r['missed']:.2f} missed) {r['dream_lost']:5.2f} lost ({r['hidden_losses']:.2f} hidden) | same keys, really "
              f"{r['same_keys_lines']:6.2f} | wrong frames {100 * r['wrong_frames']:4.1f}%, no piece {100 * r['no_piece']:4.1f}%", flush=True)
    (out / "all.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
