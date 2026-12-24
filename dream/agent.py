"""Train a small player (PPO) inside one world: the dream, or the real game as a control. Same recipe for both.

  python -m dream.agent --world dream --dreamer loop8-s0 --seed 0
  python -m dream.agent --world real --seed 0

For each piece the player looks at the board once and picks one of 40 bursts of keys: 0-3 turns, 0-5 steps left or 0-4
right, then a drop. Its reward is read from the pictures (sim.read_score): lines cleared, minus topping out, plus a hint
to stack neatly. In the dream nothing checks those pictures against the rules, so a mistake that wipes cells pays like a
cleared line. Games start again from a clean first piece after 50 pieces.
It saves a checkpoint every 10 updates, stops after --minutes with exit code 3 and continues from there next time.
"""
import argparse
import json
import sys
import time
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from . import sim
from .export import load

PIECES = 50  # per game
GAMMA, LAMBDA, OVER, HINT = 0.95, 0.9, 2.0, 0.1

CHOICES = [(turns, slide) for turns in range(4) for slide in range(-5, 5)]
LONGEST = 3 + 5 + 1
BURSTS = np.full((len(CHOICES), LONGEST), 255, np.uint8)  # 255 = the burst is over
for i, (turns, slide) in enumerate(CHOICES):
    keys = [sim.ROTATE] * turns + [sim.LEFT if slide < 0 else sim.RIGHT] * abs(slide) + [sim.DROP]
    BURSTS[i, :len(keys)] = keys


class Player(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.a, self.b = nn.Linear(420, d), nn.Linear(d, d)
        self.press, self.worth = nn.Linear(d, len(CHOICES)), nn.Linear(d, 1)
        self.press.weight = self.press.weight * 0.01  # starts out choosing evenly

    def __call__(self, x):
        h = nn.relu(self.b(nn.relu(self.a(x))))
        return self.press(h), self.worth(h)[:, 0]


def columns(cells):
    """Height of each column's stack and the holes under it."""
    lock = ((cells > 0) & (cells < 8)).reshape(-1, sim.H, sim.W)
    covered = np.maximum.accumulate(lock, 1)
    return covered.sum(1), (covered & ~lock).sum(1)


def look(cells):
    """What the player sees: locked cells, falling cells, column heights and holes."""
    h, holes = columns(cells)
    return np.concatenate([(cells > 0) & (cells < 8), cells >= 8, h / 10, holes / 5], 1).astype(np.float32)


def neatness(cells):
    """ai.cpp's score without its lines and its stack size: the heights add up to locked cells + holes, so a clean landing
    costs nothing here and only holes and bumps do."""
    h, holes = columns(cells)
    return -(0.510066 + 0.35663) * holes.sum(1) - 0.184483 * np.abs(np.diff(h, axis=1)).sum(1)


def pick(logits, rng):
    """Draw a choice for each game with the probabilities the logits stand for."""
    return (logits + rng.gumbel(size=logits.shape)).argmax(1)


def fresh(rng, n):
    return np.stack([sim.spawn(p) for p in rng.integers(0, 7, n)]) if n else np.empty((0, sim.N), np.uint8)


def world(name, dreamer=None):
    """cells, keys, next pieces -> next cells"""
    if name == "real":
        return lambda cells, keys, nxt: sim.steps(cells, keys, nxt)[0]
    model, _ = load(sim.ROOT / "runs" / dreamer)
    f = mx.compile(lambda x, a, n: model(x, a, n).argmax(-1).astype(mx.uint8))

    def go(cells, keys, nxt):  # at most 256 boards at a time, padded to a power of two (few sizes = little memory kept)
        out = []
        for i in range(0, len(cells), 256):
            part = [v[i:i + 256] for v in (cells, keys, nxt)]
            n = len(part[0])
            pad = np.r_[np.arange(n), np.zeros((1 << (n - 1).bit_length()) - n, int)]
            out.append(np.array(f(*(mx.array(v[pad]).astype(mx.int32) for v in part)))[:n])
        return np.concatenate(out)
    return go


def press(go, cells, choice, rng):
    """Play one burst in every game: next boards, lines and lost games read from the pictures."""
    cells, lines, over = cells.copy(), np.zeros(len(cells), int), np.zeros(len(cells), bool)
    for k in range(LONGEST):
        nxt = rng.integers(0, 7, len(cells)).astype(np.uint8)
        on = np.where(BURSTS[choice, k] != 255)[0]
        if not len(on):
            break
        after = go(cells[on], BURSTS[choice[on], k], nxt[on])
        l, o = sim.read_score(cells[on], after)
        lines[on] += l
        over[on] |= o
        cells[on] = after
    return cells, lines, over


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--world", choices=["dream", "real"], required=True)
    p.add_argument("--dreamer", default="loop8-s0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--updates", type=int, default=300)
    p.add_argument("--games", type=int, default=128, help="games side by side")
    p.add_argument("--steps", type=int, default=16, help="pieces per game and update")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=8, help="passes over each batch")
    p.add_argument("--parts", type=int, default=8, help="minibatches per pass")
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--minutes", type=float, default=6)
    p.add_argument("--name")
    o = p.parse_args()
    GAMES, STEPS = o.games, o.steps
    name = o.name or f"agent-{o.world}-s{o.seed}"
    run = sim.ROOT / "runs" / name
    run.mkdir(parents=True, exist_ok=True)
    if (run / "player.safetensors").exists():
        return print(f"{name}: already trained")

    mx.random.seed(1000 + o.seed)
    player = Player(o.width)
    opt = optim.Adam(optim.linear_schedule(o.lr, o.lr / 20, o.updates * o.epochs * o.parts), eps=1e-5)
    opt.init(player.trainable_parameters())
    at, spent, log = 0, 0.0, []
    rng = np.random.default_rng([o.seed, 0])
    cells, age = fresh(rng, GAMES), rng.integers(0, PIECES, GAMES)
    if (run / "ckpt.safetensors").exists():
        t, s = mx.load(str(run / "ckpt.safetensors"), return_metadata=True)
        player.load_weights([(k[2:], v) for k, v in t.items() if k.startswith("m.")])
        opt.state = tree_unflatten([(k[2:], v) for k, v in t.items() if k.startswith("o.")])
        cells, age = np.array(t["cells"]), np.array(t["age"])
        at, spent, log = json.loads(s["state"])
        rng = np.random.default_rng([o.seed, at])

    def save(at, seconds):  # one file, swapped in whole, so a crash cannot leave half a checkpoint
        t = {f"m.{k}": v for k, v in tree_flatten(player.parameters())} | {f"o.{k}": v for k, v in tree_flatten(opt.state)}
        mx.save_safetensors(str(run / "new.safetensors"), t | dict(cells=mx.array(cells), age=mx.array(age)), dict(state=json.dumps([at, seconds, log])))
        (run / "new.safetensors").replace(run / "ckpt.safetensors")

    go = world(o.world, o.dreamer)
    state = [player.state, opt.state]
    mx.eval(state)
    act = mx.compile(lambda x: player(x), inputs=player.state)
    think = lambda cells: [np.array(v) for v in act(mx.array(look(cells)))]

    def loss_fn(x, a, logp, adv, ret):
        logits, v = player(x)
        lp = logits - mx.logsumexp(logits, 1, keepdims=True)
        new = mx.take_along_axis(lp, a[:, None], 1)[:, 0]
        ratio = mx.exp(new - logp)
        policy = -mx.minimum(ratio * adv, mx.clip(ratio, 0.8, 1.2) * adv).mean()
        return policy + 0.5 * (v - ret).square().mean() + o.entropy * (mx.exp(lp) * lp).sum(1).mean()

    @partial(mx.compile, inputs=state, outputs=state)
    def learn(*b):
        loss, g = nn.value_and_grad(player, loss_fn)(*b)
        g, _ = optim.clip_grad_norm(g, 0.5)
        opt.update(player, g)
        return loss

    t0, first, sums = time.time(), at, np.zeros(2)
    while at < o.updates:
        X, A, LP, V, R, D = [], [], [], [], [], []
        for _ in range(STEPS):
            logits, v = think(cells)
            top = logits.max(1, keepdims=True)
            lp = logits - top - np.log(np.exp(logits - top).sum(1, keepdims=True))
            a = pick(lp, rng)
            after, lines, over = press(go, cells, a, rng)
            hint = np.where(over, 0, neatness(after) - neatness(cells))
            X.append(look(cells)); A.append(a); LP.append(lp[np.arange(GAMES), a]); V.append(v)
            sums += lines.sum(), over.sum()
            age += 1
            late = age >= PIECES  # cut off, not lost: add what the player expected from here on
            R.append(lines - OVER * over + HINT * hint + np.where(late & ~over, GAMMA * think(after)[1], 0))
            D.append(over | late)
            after[late] = fresh(rng, int(late.sum())); age[late] = 0
            cells = after
        last, run_adv, adv = think(cells)[1], 0, np.zeros((STEPS, GAMES), np.float32)
        for s in reversed(range(STEPS)):
            on = 1 - D[s]
            run_adv = R[s] + GAMMA * on * (last if s == STEPS - 1 else V[s + 1]) - V[s] + GAMMA * LAMBDA * on * run_adv
            adv[s] = run_adv
        X, A, LP, ret, adv = np.concatenate(X), np.concatenate(A), np.concatenate(LP), (adv + np.stack(V)).reshape(-1), adv.reshape(-1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(o.epochs):
            for idx in np.array_split(rng.permutation(len(A)), o.parts):
                mx.eval(learn(mx.array(X[idx]), mx.array(A[idx].astype(np.int32)), *(mx.array(v[idx].astype(np.float32)) for v in (LP, adv, ret))), state)
        at += 1
        if at % 10 == 0 or at == o.updates:
            per = 100 / ((at % 10 or 10) * STEPS * GAMES)
            log.append(dict(update=at, lines=round(float(sums[0] * per), 2), lost=round(float(sums[1] * per), 2)))
            print(f"{at:5d} per 100 pieces: {log[-1]['lines']:6.2f} lines {log[-1]['lost']:5.2f} games lost, {(time.time() - t0) / (at - first):.2f} s/update", flush=True)
            sums[:] = 0
            save(at, spent + time.time() - t0)
            if time.time() - t0 > o.minutes * 60 and at < o.updates:
                break
    spent += time.time() - t0
    if at < o.updates:
        print(f"{name}: paused", flush=True)
        sys.exit(3)
    player.save_weights(str(run / "player.safetensors"))
    (run / "config.json").write_text(json.dumps(dict(vars(o), seconds=round(spent), pieces=at * STEPS * GAMES, log=log), indent=1))
    print(f"{name}: done, {spent / 60:.1f} min, peak {mx.get_peak_memory() / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
