# Dream Tetris

Tetris with no game code: a tiny neural network looks at the board and your key press and draws the next board. The page
runs it next to a real game driven by the same keys, and every cell the dream gets wrong glows red.

```bash
python3 serve.py        # opens http://127.0.0.1:8137
```

## How it works
- **Real rules**: `sim/sim.cpp`. One frame = `step(cells, action, next piece)`. Actions: noop (fall one row), left, right,
  rotate, drop. The visible board plus the two inputs decide the next frame completely, so there is nothing hidden to guess.
  If a new piece does not fit, the board empties and the next game starts in the same frame.
- **Dreamer**: `dream/model.py`. 200 tokens, one per cell, 15 possible states each. One block (attention along rows, then
  along columns, then an MLP) is run 1, 2, 4 or 8 times with the same weights.
- **Comparison networks**: 4 or 8 different blocks run once each, narrower so that the parameter count is about the same.
- **Browser**: `web/`. The rules again in JavaScript (`sim.js`) and the network's maths in C compiled to WebAssembly
  (`src/dreamer.c`). `tests/parity.mjs` checks both against C++ and Python.

## Results
Two training runs (seeds) per network. Percentages are the mean of the two, with both seeds in brackets. The test is on
games no network trained on: 40,000 ordinary frames and 10,445 real line clears. A frame counts only if all 200 cells are
right. Survival = frames until the first wrong cell when the network runs on its own pictures (256 games per seed).

| Network | Parameters | Multiply-adds per frame | Frames exactly right | 1-line clears | 2-line clears | 3-line clears | 4-line clears | Median survival, seed 0 / 1 |
|---|---|---|---|---|---|---|---|---|
| 1 loop | 70,967 | 14M | 65.1 (64.0–66.1) | 6.2 (6.1–6.3) | 3.0 (2.7–3.3) | 3.9 (3.7–4.0) | 6.0 (5.5–6.4) | 5 / 4 |
| 2 loops | 70,967 | 28M | 82.6 (82.4–82.8) | 43.2 (40.1–46.3) | 26.1 (19.8–32.5) | 38.7 (33.6–43.8) | 71.8 (70.7–72.9) | 10 / 6 |
| 4 loops | 70,967 | 56M | 92.1 (91.4–92.7) | 72.8 (69.1–76.5) | 75.0 (72.8–77.3) | 80.9 (79.2–82.6) | 96.7 (96.0–97.4) | 32 / 50 |
| 8 loops | 70,967 | 111M | 94.5 (93.1–95.9) | 89.3 (88.8–89.8) | 82.8 (78.1–87.4) | 81.2 (79.4–83.0) | 97.0 (96.8–97.2) | 109 / 51 |
| 4 separate layers | 69,839 | 15M | 91.3 (91.0–91.5) | 75.7 (75.5–75.9) | 67.3 (62.1–72.5) | 82.0 (80.2–83.7) | 98.6 (98.5–98.7) | 29 / 27 |
| 8 separate layers | 72,615 | 16M | 92.1 (92.0–92.2) | 76.2 (74.8–77.6) | 68.3 (62.0–74.7) | 79.7 (73.8–85.6) | 97.1 (96.3–97.8) | 48 / 33 |

- **Same number of weights**: 8 loops beat 8 separate layers on 1- and 2-line clears, and the two seeds of one do not overlap
  with the two seeds of the other. On 3- and 4-line clears there is no clear difference.
- **Same amount of work**: looping is not cheap. 8 loops do about 7 times the multiply-adds of 8 separate layers. At roughly
  equal work (14-16M), separate layers win easily: 91-92% of frames against 65% for 1 loop.
- **Two seeds are few.** Survival moves a lot between them (109 and 51 frames for 8 loops), so read it as a rough order.
- **No dream lasts**: none got through all 2,000 frames; the longest stayed perfect for 658.
- **Not learned by heart**: none of the 10,445 line-clear test frames occurs in seed 0's training data. Of the 40,000 ordinary
  ones 633 do, 418 of them plain moves (`python -m tests.overlap 0`; seed 1 not checked).

The page shows the same numbers rounded down, so that nothing reads 100% unless it is.

## Train and score
```bash
uv sync --python 3.12
./train_all.sh 0 1      # every network, seeds 0 and 1; safe to stop and restart
.venv/bin/python -m dream.report
```

## A player that learns inside the dream
```bash
./train_agents.sh loop8-s0 0 1 2    # hours; mains power only; safe to stop and restart
```
A small player is trained with only the dream as its world, then plays the real game. Its reward is read from the pictures,
so a dream mistake that wipes cells pays like a cleared line. As a control, the same recipe is also trained in the real
game. `dream/agent_score.py` compares every dream frame with the rules applied to the same board. No results yet.

## Tests
```bash
.venv/bin/python -m pytest -q                                  # rules, network and scoring
.venv/bin/python -m tests.make_parity /tmp/parity loop8 layers8 && node tests/parity.mjs /tmp/parity
.venv/bin/python -m tests.play shots                           # plays the page in Chrome
```
