"""The dreamer: board cells + action + next piece -> the next board's cells.

200 tokens, one per cell. A block attends along rows, then along columns, then runs a small MLP; attention
over a row or a column is enough for Tetris (is this row full? how many full rows are below me?) and costs
30 cells per token instead of 200.

loops > 0: ONE block, run `loops` times. loops == 0: `layers` different blocks, each run once.
The input embedding is added back in before every block in both cases.
"""
import mlx.core as mx
import mlx.nn as nn

from .sim import ACTIONS, H, STATES, W

mx.set_cache_limit(512 << 20)  # every script here imports this file: never keep more than 0.5 GB of freed GPU memory


class LineAttention(nn.Module):
    """Attention among the `n` cells of a line, with a learned bias per head and distance."""

    def __init__(self, d, heads, n):
        super().__init__()
        self.heads, self.n = heads, n
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.bias = mx.zeros((heads, 2 * n - 1))
        self._dist = mx.arange(n)[None] - mx.arange(n)[:, None] + n - 1  # [query, key] -> key - query

    def __call__(self, x):  # (B, lines, n, d)
        b, lines, n, d = x.shape
        q, k, v = (t.reshape(b * lines, n, self.heads, -1).swapaxes(1, 2) for t in mx.split(self.qkv(x), 3, -1))
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=(d // self.heads) ** -0.5,
                                                 mask=self.bias[:, self._dist].astype(x.dtype))
        return self.out(y.swapaxes(1, 2).reshape(b, lines, n, d))


class Block(nn.Module):
    def __init__(self, d, heads, hidden):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.RMSNorm(d), nn.RMSNorm(d), nn.RMSNorm(d)
        self.row, self.col = LineAttention(d, heads, W), LineAttention(d, heads, H)
        self.up, self.down = nn.Linear(d, hidden), nn.Linear(hidden, d)

    def __call__(self, h):  # (B, H, W, d)
        h = h + self.row(self.n1(h))
        h = h + self.col(self.n2(h).swapaxes(1, 2)).swapaxes(1, 2)
        return h + self.down(nn.relu(self.up(self.n3(h))))


class Dreamer(nn.Module):
    def __init__(self, d=64, heads=4, loops=4, layers=1, hidden=0):
        super().__init__()
        assert (loops > 0) != (layers > 1)
        hidden = hidden or 4 * d
        self.config = dict(d=d, heads=heads, loops=loops, layers=layers, hidden=hidden)
        self.cell, self.action, self.next = nn.Embedding(STATES, d), nn.Embedding(len(ACTIONS), d), nn.Embedding(7, d)
        self.rowpos, self.colpos = mx.random.normal((H, 1, d)) * d**-0.5, mx.random.normal((1, W, d)) * d**-0.5
        self.blocks = [Block(d, heads, hidden) for _ in range(layers)]
        self.norm, self.head = nn.RMSNorm(d), nn.Linear(d, STATES)

    def __call__(self, cells, action, nxt):  # (B, 200), (B,), (B,) -> (B, 200, 15)
        b = cells.shape[0]
        e = self.cell(cells.reshape(b, H, W)) + self.rowpos + self.colpos
        e = e + (self.action(action) + self.next(nxt))[:, None, None]
        h = 0
        for block in self.blocks * max(1, self.config["loops"]):
            h = block(h + e)
        return self.head(self.norm(h)).reshape(b, H * W, STATES)


def multiply_adds(config):
    """Multiplications (each with its addition) to draw one frame. Norms, softmax and the input embedding are left out."""
    d, hidden = config["d"], config.get("hidden") or 4 * config["d"]
    attention = 2 * 4 * d * d + 2 * d * (W + H)  # row and column: queries, keys, values, output; then scores and sums
    return W * H * ((attention + 2 * d * hidden) * max(config["loops"], config["layers"]) + d * STATES)


def n_params(model):
    from mlx.utils import tree_flatten
    return sum(v.size for _, v in tree_flatten(model.parameters()))
