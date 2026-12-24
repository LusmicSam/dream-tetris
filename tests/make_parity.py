"""Frames and Python model outputs for tests/parity.mjs. Usage: make_parity.py <out dir> [model names in web/data]"""
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

from dream import sim
from dream.export import load

mx.set_default_device(mx.cpu)  # leaves the GPU to training jobs

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
b, a, n, c, nb = [], [], [], [], []
for policy in range(4):
    B, A, X, K = sim.play(sim.TEST | (7000 + policy), policy, 20_000)
    b.append(B[:-1]); nb.append(B[1:]); a.append(A); n.append(X); c.append(K)
q = {k: 250 for k in sim.CATS}
extra = sim.batch(sim.TEST | 7100, q, 50_000)
b.append(extra["inp"]); nb.append(extra["out"]); a.append(extra["action"]); n.append(extra["next"]); c.append(extra["cat"])
for name, v in dict(inp=b, out=nb, action=a, next=n, cat=c).items():
    np.concatenate(v).tofile(out / f"{name}.bin")
models = {}
k = len(extra["cat"])
for name in sys.argv[2:]:
    m, _ = load(json.loads((sim.ROOT / f"web/data/{name}.json").read_text())["run"])
    lg = [np.array(m(*(mx.array(extra[f][i:i + 125]).astype(mx.int32) for f in ("inp", "action", "next"))), np.float32)
          for i in range(0, k, 125)]
    np.concatenate(lg).tofile(out / f"{name}.logits.bin")
    models[name] = k
(out / "index.json").write_text(json.dumps(dict(frames=int(sum(map(len, c))), last=k, models=models)))
