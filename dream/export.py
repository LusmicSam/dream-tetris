"""Write a trained model for the browser: <name>.json (config + where each tensor is) and <name>.bin (float32)."""
import json
import sys
from pathlib import Path

import numpy as np
from mlx.utils import tree_flatten

from .model import Dreamer, n_params
from .sim import ROOT


def load(run):
    cfg = json.loads((Path(run) / "config.json").read_text())
    m = Dreamer(**cfg["model"])
    m.load_weights(str(Path(run) / "model.safetensors"))
    return m, cfg


def export(model, name, out=ROOT / "web/data", **extra):
    tensors, parts, at = {}, [], 0
    for k, v in tree_flatten(model.parameters()):
        if "_dist" in k:
            continue
        a = np.array(v, np.float32).reshape(-1)
        tensors[k] = [at, a.size]
        parts.append(a)
        at += a.size
    (out / f"{name}.bin").write_bytes(np.concatenate(parts).tobytes())
    (out / f"{name}.json").write_text(json.dumps(dict(config=model.config, params=n_params(model), tensors=tensors, **extra)))
