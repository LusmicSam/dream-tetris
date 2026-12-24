import numpy as np

from dream import sim


def test_score_read_from_pictures_is_exact_in_the_real_game():
    seen = np.zeros(len(sim.CATS), int)
    for policy in range(4):
        for seed in range(10):
            b, _, _, c = sim.play(sim.TEST | (55 << 8) | seed, policy, 20_000)
            lines, over = sim.read_score(b[:-1], b[1:])
            c = c.astype(int)
            assert (lines == np.where((c >= 2) & (c <= 5), c - 1, 0)).all()
            assert (over == (c == sim.CATS.index("over"))).all()
            seen += np.bincount(c, minlength=len(seen))
    assert (seen > 0).all()


def test_many_games_at_once_equal_one_at_a_time():
    d = sim.batch(sim.TEST | 77, {c: 20 for c in sim.CATS}, 20_000)
    out, cats = sim.steps(d["inp"], d["action"], d["next"])
    assert (out == d["out"]).all() and (cats == d["cat"]).all()
    broken = d["inp"].copy(); broken[:, :][broken >= 8] = 0  # the falling piece is gone
    out, cats = sim.steps(broken, d["action"], d["next"])
    assert (cats == -1).all() and (out == broken).all()


def test_the_heuristic_player_clears_lines_and_survives():
    rng = np.random.default_rng(0)
    b = np.stack([sim.spawn(p) for p in rng.integers(0, 7, 32)])
    lines = overs = 0
    for _ in range(1500):
        b, c = sim.steps(b, sim.heuristic(b), rng.integers(0, 7, 32))
        lines += np.clip(c - 1, 0, 4)[(c >= 2) & (c <= 5)].sum()
        overs += (c == 6).sum()
    assert lines > 32 * 60 and overs < 16
