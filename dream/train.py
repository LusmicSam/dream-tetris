"""Train one dreamer. Stops after --minutes and picks up from its checkpoint next time (exit code 3 = not done yet).

  python -m dream.train --loops 4 --seed 0            # one shared block, run 4 times
  python -m dream.train --loops 0 --layers 4 --d 32   # 4 different blocks, about the same parameter count
"""
import argparse
import json
import math
import queue
import sys
import threading
import time
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from . import sim
from .model import Dreamer, n_params

# Shares of a training batch. Real play is mostly plain falls and slides, with well under 1% multi-line clears.
MIX = dict(move=.17, turn=.10, blocked=.13, lock=.24, clear1=.10, clear2=.07, clear3=.055, clear4=.055, over=.08)
KEYS = ("inp", "action", "next", "out")


def to_mx(d, idx):
    return [mx.array(d[k][idx]).astype(mx.int32) for k in KEYS]


def exact(model, d, bs=64):  # small batches: at 250 this used more memory than training
    """Per example: is every one of the 200 cells right?"""
    ok, f = [], mx.compile(lambda x, a, n, y: (model(x, a, n).argmax(-1) == y).all(-1))
    for i in range(0, len(d["cat"]), bs):
        ok.append(np.array(f(*to_mx(d, slice(i, i + bs)))))
    return np.concatenate(ok)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--loops", type=int, default=4)
    p.add_argument("--layers", type=int, default=1)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--hidden", type=int, default=0, help="width inside the MLP (0 = 4 x d)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--changed", type=float, default=4, help="extra loss weight on cells that change or hold the falling piece")
    p.add_argument("--minutes", type=float, default=6)
    p.add_argument("--name")
    o = p.parse_args()
    name = o.name or (f"loop{o.loops}" if o.loops else f"layers{o.layers}") + f"-s{o.seed}"
    run = sim.ROOT / "runs" / name
    run.mkdir(parents=True, exist_ok=True)
    if (run / "model.safetensors").exists():
        return print(f"{name}: already trained")

    mx.random.seed(o.seed)
    model = Dreamer(d=o.d, loops=o.loops, layers=o.layers, hidden=o.hidden)
    warm = min(300, o.steps // 10)
    sched = optim.join_schedules([optim.linear_schedule(o.lr / 1e3, o.lr, warm), optim.cosine_decay(o.lr, o.steps - warm, o.lr / 1e3)], [warm])
    opt = optim.AdamW(sched, weight_decay=0.01)
    opt.init(model.trainable_parameters())
    at, spent, log = 0, 0.0, []
    if (run / "ckpt.safetensors").exists():
        t = mx.load(str(run / "ckpt.safetensors"))
        model.load_weights([(k[2:], v) for k, v in t.items() if k.startswith("m.")])
        opt.state = tree_unflatten([(k[2:], v) for k, v in t.items() if k.startswith("o.")])
        s = json.loads((run / "ckpt.json").read_text())
        at, spent, log = s["step"], s["seconds"], s["log"]
    state = [model.state, opt.state]
    mx.eval(state)
    print(f"{name}: {n_params(model)} parameters, from step {at}/{o.steps}", flush=True)

    per = 256  # steps per chunk of data
    counts = {c: int(f * per * o.batch) for c, f in MIX.items()}
    counts["move"] += per * o.batch - sum(counts.values())
    chunks = queue.Queue(1)

    def produce():
        for c in range(at // per, o.steps // per + 1):
            chunks.put(sim.batch(o.seed * 1_000_000 + c + 1, counts))
    threading.Thread(target=produce, daemon=True).start()

    def loss_fn(params, x, a, n, y):  # maths in bfloat16, weights kept in float32
        model.update(tree_map(lambda t: t.astype(mx.bfloat16) if t.dtype == mx.float32 else t, params))
        ce = nn.losses.cross_entropy(model(x, a, n).astype(mx.float32), y)
        return (ce * (1 + o.changed * ((x != y) | (x >= 8) | (y >= 8)))).mean()

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x, a, n, y):
        params = model.trainable_parameters()
        loss, g = mx.value_and_grad(loss_fn)(params, x, a, n, y)
        model.update(params)
        g, _ = optim.clip_grad_norm(g, 1.0)
        opt.update(model, g)
        return loss

    quick = sim.batch(sim.TEST | 1, {c: 250 for c in sim.CATS}, 50_000)
    t0, d, losses = time.time(), chunks.get(), []
    while at < o.steps:
        i = at % per
        if i == 0 and losses:
            d = chunks.get()
        loss = step(*to_mx(d, slice(i * o.batch, (i + 1) * o.batch)))
        mx.async_eval(loss, state)
        losses.append(loss)
        at += 1
        if len(losses) > 1:  # one step queued up; three took 5.5 GB with 8 loops, one takes 1.9
            losses[-2] = losses[-2].item()
            if not math.isfinite(losses[-2]):
                sys.exit(f"{name}: loss is {losses[-2]} at step {at - 1}")
        if at % 1000 == 0 or at == o.steps:
            ok = exact(model, quick)
            by = {c: round(float(ok[quick["cat"] == k].mean()), 3) for k, c in enumerate(sim.CATS)}
            log.append(dict(step=at, loss=float(np.mean([float(l) for l in losses[-500:]])), exact=by))
            print(f"{at:6d} loss {log[-1]['loss']:.5f} {by} {(time.time() - t0) / len(losses) * 1e3:.0f} ms/step", flush=True)
        if time.time() - t0 > o.minutes * 60 and at < o.steps:
            break
    spent += time.time() - t0
    done = at == o.steps
    if not done:
        t = {f"m.{k}": v for k, v in tree_flatten(model.parameters())} | {f"o.{k}": v for k, v in tree_flatten(opt.state)}
        mx.save_safetensors(str(run / "ckpt.safetensors"), t)
        (run / "ckpt.json").write_text(json.dumps(dict(step=at, seconds=spent, log=log)))
        print(f"{name}: paused at step {at}", flush=True)
        sys.exit(3)
    model.save_weights(str(run / "model.safetensors"))
    (run / "config.json").write_text(json.dumps(dict(model=model.config, params=n_params(model), train=vars(o), seconds=round(spent), log=log), indent=1))
    for f in ("ckpt.safetensors", "ckpt.json"):
        (run / f).unlink(missing_ok=True)
    print(f"{name}: done, {spent / 60:.1f} min, peak {mx.get_peak_memory() / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
