import itertools

import numpy as np
import pytest

from dream import sim
from dream.sim import DROP, LEFT, NOOP, RIGHT, ROTATE

I, O, T, S, Z, J, L = range(7)
NROT = [2, 1, 4, 2, 2, 4, 4]


def board(rows):
    """Bottom rows of a board; '.' empty, digits locked, 'A'-'G' falling."""
    b = np.zeros((20, 10), np.uint8)
    for y, row in zip(range(20 - len(rows), 20), rows):
        b[y] = [".1234567ABCDEFG".index(c) for c in row]
    return b.reshape(-1)


def text(cells, n):
    return sim.show(cells).split("\n")[-n:]


def locked(cells):
    return np.where(cells >= 8, 0, cells)


def put(locked_rows, p, r, x, y):
    b = board(locked_rows)
    assert sim.C.sim_fits(b.ctypes.data, p, r, x, y)
    sim.C.sim_paint(b.ctypes.data, p, r, x, y, 8)
    return b


def test_visible_cells_name_one_position():
    """No hidden state: every reachable (piece, rotation, x, y) looks different."""
    seen = {}
    empty = np.zeros(200, np.uint8)
    for p in range(7):
        for r, x, y in itertools.product(range(NROT[p]), range(-3, 10), range(-3, 20)):
            if not sim.C.sim_fits(empty.ctypes.data, p, r, x, y):
                continue
            b = empty.copy()
            sim.C.sim_paint(b.ctypes.data, p, r, x, y, 8)
            assert seen.setdefault(b.tobytes(), (p, r, x, y)) == (p, r, x, y)
            assert (b >= 8).sum() == 4
    assert len(seen) > 1500


def test_spawn_is_whole_and_on_the_top_row():
    for p in range(7):
        b = sim.spawn(p).reshape(20, 10)
        assert (b == 8 + p).sum() == 4 and b[0].any()


def test_noop_falls_one_row_and_moves_do_not():
    b = sim.spawn(T)
    down, cat = sim.step(b, NOOP, I)
    assert cat == "move" and (down.reshape(20, 10)[1:] == b.reshape(20, 10)[:-1]).all()
    left, _ = sim.step(b, LEFT, I)
    assert (left.reshape(20, 10)[:, :-1] == b.reshape(20, 10)[:, 1:]).all()
    right, _ = sim.step(b, RIGHT, I)
    assert (right.reshape(20, 10)[:, 1:] == b.reshape(20, 10)[:, :-1]).all()


def test_walls_stop_a_piece():
    b = sim.spawn(O)
    for _ in range(3):
        b, _ = sim.step(b, LEFT, I)
    # an O is 2 wide and starts at column 4: a 4th step reaches the wall, a 5th does nothing
    b, _ = sim.step(b, LEFT, I)
    assert b.reshape(20, 10)[0, 0] == 9
    again, _ = sim.step(b, LEFT, I)
    assert (again == b).all()


def test_locked_cells_block_moves_and_rotation():
    b = put(["..4......."] * 4, I, 0, 1, 16)  # upright I in column 3, wall of blocks in column 2
    assert (sim.step(b, LEFT, O)[0] == b).all()
    assert (sim.step(b, ROTATE, O)[0] == b).all()


@pytest.mark.parametrize("p", range(7))
def test_rotation_cycles(p):
    b = first = sim.step(sim.step(sim.spawn(p), NOOP, I)[0], NOOP, I)[0]
    looks = set()
    for _ in range(NROT[p]):
        looks.add(b.tobytes())
        b, _ = sim.step(b, ROTATE, I)
    assert (b == first).all() and len(looks) == NROT[p]


def test_frames_that_change_nothing_are_named_blocked():
    b = put(["..4......."] * 4, I, 0, 1, 16)
    assert sim.step(b, LEFT, O)[1] == sim.step(b, ROTATE, O)[1] == "blocked"
    assert sim.step(b, RIGHT, O)[1] == "move"
    assert sim.step(sim.spawn(T), ROTATE, O)[1] == "turn"
    assert sim.step(sim.spawn(O), ROTATE, T)[1] == "blocked"  # turning a square does nothing
    for policy in range(4):
        b, a, _, c = sim.play(sim.TEST | 98, policy, 3000)
        same = (b[1:] == b[:-1]).all(1)
        assert ((c == sim.CATS.index("blocked")) == same).all()
        assert ((c == sim.CATS.index("turn")) <= (a == ROTATE)).all()


def test_drop_equals_falling_to_the_floor():
    rng = np.random.default_rng(0)
    for seed in range(200):
        b, *_ = sim.play(sim.TEST | seed, 2, 60)
        b, nxt = b[-1], int(rng.integers(7))
        want, cat = sim.step(b, DROP, nxt)
        c = "move"
        while c == "move":
            b, c = sim.step(b, NOOP, nxt)
        assert (b == want).all() and c == cat


def test_single_clear_shifts_the_rows_above():
    b = put([".5........", "....66....", "111.111111"], I, 0, 1, 0)
    out, cat = sim.step(b, DROP, O)
    assert cat == "clear1"
    assert text(locked(out), 6) == ["..........", "..........", "..........", "...1......", ".5.1......", "...166...."]
    assert (out >= 8).sum() == 4 and out.max() == 9  # the next piece, O, is on the board


def test_two_separate_rows_clear_and_the_row_between_stays():
    b = put(["2.........", "333.333333", "44.....4.4", "555.555555"], I, 0, 1, 0)
    out, cat = sim.step(b, DROP, T)
    assert cat == "clear2"
    assert text(locked(out), 4) == ["..........", "..........", "2..1......", "44.1...4.4"]


def test_three_rows():
    b = put(["7........7", "111.111111", "222.222222", "333.333333", "4........."], I, 0, 1, 0)
    b2, cat = sim.step(b, DROP, T)
    # the I falls past the three full rows to the floor, so its top cell is in the highest of them
    assert cat == "clear3"
    assert text(locked(b2), 3) == ["..........", "7........7", "4..1......"]


def test_four_rows():
    b = put([".6......6.", "111.111111", "222.222222", "333.333333", "444.444444"], I, 0, 1, 0)
    out, cat = sim.step(b, DROP, T)
    assert cat == "clear4" and text(locked(out), 2) == ["..........", ".6......6."]


def test_blocks_do_not_cascade_after_a_clear():
    b = put(["55........", "111111111."], I, 0, 7, 0)
    out, cat = sim.step(b, DROP, T)
    assert cat == "clear1"
    assert text(locked(out), 4) == ["..........", ".........1", ".........1", "55.......1"]


def test_clear_by_a_soft_landing():
    b = put(["111111111."], I, 0, 7, 16)
    out, cat = sim.step(b, NOOP, T)
    assert cat == "clear1" and text(locked(out), 3) == [".........1"] * 3


def test_topping_out_restarts_with_the_next_piece():
    b = put(["1...3....."] * 17, I, 0, 0, 3)
    b.reshape(20, 10)[1:3, 4] = 2  # the spawn columns are now blocked near the top
    out, cat = sim.step(b, DROP, J)
    assert cat == "over" and (out == sim.spawn(J)).all()


def test_play_is_repeatable_and_every_frame_follows_the_rules():
    for policy in range(4):
        b, a, n, c = sim.play(sim.TEST | 99, policy, 1500)
        b2, *_ = sim.play(sim.TEST | 99, policy, 1500)
        assert (b == b2).all()
        for t in range(1500):
            out, cat = sim.step(b[t], int(a[t]), int(n[t]))
            assert (out == b[t + 1]).all() and cat == sim.CATS[c[t]]
            assert not locked(out).reshape(20, 10).astype(bool).all(1).any()  # never a full row left


def test_batch_has_the_asked_mix_and_true_labels():
    q = dict(move=300, lock=200, clear1=100, clear2=100, clear3=50, clear4=50, over=100, turn=60, blocked=70)
    d = sim.batch(7, q, min_frames=20_000)
    assert {c: int((d["cat"] == i).sum()) for i, c in enumerate(sim.CATS)} == q
    for i in range(len(d["cat"])):
        out, cat = sim.step(d["inp"][i], int(d["action"][i]), int(d["next"][i]))
        assert (out == d["out"][i]).all() and cat == sim.CATS[d["cat"][i]]
