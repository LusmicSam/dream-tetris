import numpy as np
import pytest

from dream import sim
from dream.agent import BURSTS, LONGEST, fresh, world
from dream.agent_score import NONE, plan, players, roll, score

REAL = world("real")


def test_every_burst_ends_with_its_only_drop():
    for b in BURSTS:
        keys = b[b != NONE]
        assert keys[-1] == sim.DROP and (keys == sim.DROP).sum() == 1 and (b[len(keys):] == NONE).all()


def test_heuristic_bursts_equal_the_heuristic_key_by_key():
    rng = np.random.default_rng(3)
    cells = fresh(rng, 64)
    for _ in range(40):
        slow, nxt = cells.copy(), rng.integers(0, 7, 64)
        landed = np.zeros(64, bool)
        for _ in range(LONGEST):
            on = np.where(~landed)[0]
            if len(on):
                a = sim.heuristic(slow[on])
                slow[on] = sim.steps(slow[on], a, nxt[on])[0]
                landed[on] = a == sim.DROP
        assert landed.all()
        b, _ = roll(REAL, cells, np.broadcast_to(nxt.astype(np.uint8), (1, LONGEST, 64)), lambda p, c: plan(c))
        assert (b[0, -1] == slow).all()
        cells = slow


def test_a_perfect_dream_has_nothing_fake():
    r, saved = score(players([])["heuristic"], REAL, REAL, 32, 30)
    assert r["real_lines"] > 20 and r["real_lines"] == r["dream_lines"] == r["same_keys_lines"]
    assert not any(r[k] for k in ("fake", "missed", "hidden_losses", "made_up_losses", "wrong_frames", "no_piece")) and not saved["gap"].any()


def test_planted_dream_mistakes_are_caught():
    """A dream that wipes the bottom two rows whenever a piece lands on a board with at least 16 locked cells there, and one
    that never shows a lost game."""
    wipes = []

    def wiper(cells, keys, nxt):
        out, cats = sim.steps(cells, keys, nxt)
        low = ((out > 0) & (out < 8))[:, -20:].sum(1)
        cheat = (keys == sim.DROP) & (cats == sim.CATS.index("lock")) & (low >= 16)
        out[cheat, -20:] = 0
        wipes.append(cheat.sum())
        return out
    r, saved = score(players([])["heuristic"], wiper, REAL, 32, 30)
    assert sum(wipes) > 20 and r["fake"] == pytest.approx(100 * sum(wipes) / (32 * 30))  # 16-19 cells gone reads as one line
    assert r["fake_by_what_should_happen"]["lock"] == r["fake"] and r["wrong_frames"] > 0
    assert (np.diff(saved["gap"]) <= 0).all() and (saved["dream"][0, 0] == saved["real"][0, 0]).all()

    cells = saved["dream"][0, 0]  # the replay in the real game must use the keys pressed in the dream
    for p in range(30):
        for k in range(LONGEST):
            on = saved["keys"][p, k] != NONE
            cells = np.where(on[:, None], sim.steps(cells, np.where(on, saved["keys"][p, k], 0), saved["nexts"][p, k])[0], cells)
        assert (cells == saved["real"][p, -1]).all()
    assert saved["gap"].max() > 0

    def immortal(cells, keys, nxt):
        out, cats = sim.steps(cells, keys, nxt)
        out[cats == sim.CATS.index("over")] = cells[cats == sim.CATS.index("over")]
        return out
    straight = lambda cells, rng: np.repeat(np.array([[sim.DROP] + [NONE] * (LONGEST - 1)], np.uint8), len(cells), 0)
    r, _ = score(straight, immortal, REAL, 32, 30)
    assert r["hidden_losses"] > 0 and r["dream_lost"] == 0 and r["real_lost"] > 0
