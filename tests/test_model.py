import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from dream import sim
from dream.model import Dreamer, multiply_adds, n_params

CPU = mx.cpu


def inputs(k=4):
    b, a, n, _ = sim.play(sim.TEST | 3, 1, k)
    return [mx.array(v).astype(mx.int32) for v in (b[:-1], a, n)]


def test_loops_add_work_but_no_parameters():
    with mx.stream(CPU):
        sizes = {l: n_params(Dreamer(loops=l)) for l in (1, 2, 4, 8)}
        flat = [n_params(Dreamer(d=32, loops=0, layers=4)), n_params(Dreamer(d=24, loops=0, layers=8, hidden=80))]
    assert len(set(sizes.values())) == 1
    assert all(abs(n / sizes[1] - 1) < 0.05 for n in flat)


def test_multiply_adds_count_the_real_matrices():
    """Every weight matrix is used once per cell and run; attention adds 2 x width x 30 for each cell."""
    with mx.stream(CPU):
        for kw in (dict(loops=8), dict(d=32, loops=0, layers=4), dict(d=24, loops=0, layers=8, hidden=80)):
            m = Dreamer(**kw)
            c = m.config
            size = lambda name: sum(v.size for k, v in tree_flatten(m.parameters()) if name in k and k.endswith("weight") and v.ndim == 2)
            want = 200 * (size("blocks") * max(1, c["loops"]) + size("head") + 60 * c["d"] * max(c["loops"], c["layers"]))
            assert multiply_adds(c) == want


def test_one_block_really_is_shared():
    with mx.stream(CPU):
        m = Dreamer(loops=4)
        assert len({k.split(".")[1] for k, _ in tree_flatten(m.parameters()) if k.startswith("blocks.")}) == 1
        x = inputs()
        four = m(*x)
        m.config["loops"] = 2
        assert not mx.allclose(four, m(*x)).item()  # and the loop count changes the answer


def test_every_input_reaches_the_output():
    with mx.stream(CPU):
        m = Dreamer(loops=2)
        x, a, n = inputs()
        base = np.array(m(x, a, n))
        assert not np.allclose(base, np.array(m(x, (a + 1) % 5, n)))
        assert not np.allclose(base, np.array(m(x, a, (n + 1) % 7)))
        far = np.array(x); far[:, 199] = 3  # bottom right cell
        moved = np.abs(np.array(m(mx.array(far), a, n)) - base).max((0, 2))
        assert moved[0] > 0  # can be felt in the top left cell
