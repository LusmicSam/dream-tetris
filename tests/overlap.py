"""How many test frames (board + key + next piece) also occur in a training stream? Usage: overlap.py <seed>"""
import sys

import numpy as np

from dream import evaluate, sim
from dream.train import MIX

BATCH, STEPS, PER = 64, 6000, 256
seed = int(sys.argv[1])
counts = {c: int(f * PER * BATCH) for c, f in MIX.items()}
counts["move"] += PER * BATCH - sum(counts.values())
key = lambda b, a, n: {r.tobytes() for r in np.concatenate([b, a[:, None], n[:, None]], 1)}
train = set()
for c in range(STEPS // PER + 1):
    d = sim.batch(seed * 1_000_000 + c + 1, counts)
    train |= key(d["inp"], d["action"], d["next"])
t = evaluate.testset()
print(f"{len(train):,} different training frames")
for p in ("nat", "clr"):
    rows = np.concatenate([t[f"{p}_inp"], t[f"{p}_action"][:, None], t[f"{p}_next"][:, None]], 1)
    hit = np.array([r.tobytes() in train for r in rows])
    c = t[f"{p}_cat"]
    print(p, f"{hit.sum()} of {len(hit)} test frames also in training", {n: int(hit[c == k].sum()) for k, n in enumerate(sim.CATS) if (c == k).any()})
