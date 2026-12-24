"""Pool every scored run by network, write the page's results.json, export the networks, print a markdown table."""
import json
from collections import defaultdict

import numpy as np

from . import sim
from .evaluate import CAP, GAMES
from .export import export, load
from .model import multiply_adds

ORDER = [("loop1", "1 loop"), ("loop2", "2 loops"), ("loop4", "4 loops"), ("loop8", "8 loops"), ("layers4", "4 separate layers"), ("layers8", "8 separate layers")]


def main():
    groups = defaultdict(list)
    for f in sorted((sim.ROOT / "runs").glob("*-s*/eval.json")):
        r = json.loads(f.read_text())
        groups[r["name"].rsplit("-s", 1)[0]].append(r)
    models, rows = [], []
    for key, label in ORDER:
        rs = groups.get(key)
        if not rs:
            continue
        rate = lambda r, c: r["clears"][c][0] / r["clears"][c][1]
        clears = [float(np.mean([rate(r, c) for r in rs])) for c in ("clear1", "clear2", "clear3", "clear4")]
        life = sorted(x for r in rs for x in r["life"])
        models.append(dict(key=key, label=label, params=rs[0]["params"], macs=multiply_adds(rs[0]["model"]), seeds=[r["seed"] for r in rs],
                           exact=float(np.mean([r["exact"] for r in rs])), clears=clears, life=life,
                           median=float(np.median(life)), never=float(np.mean([x >= CAP for x in life]))))
        best = max(rs, key=lambda r: np.mean(r["life"]))  # the browser gets the seed whose dreams last longest
        export(load(sim.ROOT / "runs" / best["name"])[0], key, run=f"runs/{best['name']}")
        m = models[-1]
        span = lambda v: f"{100 * np.mean(v):.2f} ({100 * min(v):.2f}–{100 * max(v):.2f})"
        rows.append([label, f"{m['params']:,}", f"{m['macs'] / 1e6:.0f}M", len(rs), span([r["exact"] for r in rs]),
                     *(span([rate(r, c) for r in rs]) for c in ("clear1", "clear2", "clear3", "clear4")),
                     " / ".join(f"{np.median(r['life']):.0f}" for r in rs), life[-1],
                     " / ".join(f"{r['train_seconds'] / 60:.0f}" for r in rs)])
    seeds = sorted({len(m["seeds"]) for m in models})
    best = max(models, key=lambda m: np.mean(m["life"]))["key"]
    n = len(models[0]["life"])
    note = (f"Each line pools {n:,} unseen games ({len(models[0]['seeds'])} training seed{'s' if seeds[-1] > 1 else ''} per network, "
            f"{GAMES} games from each of four kinds of player). A dream is out at its first wrong cell. Games stop at {CAP:,} frames; {sum(x >= CAP for m in models for x in m['life'])} dreams got that far. All networks have about 70,000 parameters, but not the same amount of work: "
            f"see the multiply-adds column.")
    (sim.ROOT / "web/data/results.json").write_text(json.dumps(dict(cap=CAP, games=GAMES * 4, best=best, note=note, models=models)))
    head = ["network", "params", "multiply-adds per frame", "seeds", "all frames %", "1-line %", "2-line %", "3-line %", "4-line %", "median survival (per seed)",
            "longest dream", "train min"]
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(map(str, r)) + " |")


if __name__ == "__main__":
    main()
