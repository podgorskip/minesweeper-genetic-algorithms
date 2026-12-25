# Next Steps — Guide

## Current Status
- **Completed:**
  - Board & game rules: `src/minesweeper/model/board.py`, `src/minesweeper/model/game.py`, `src/minesweeper/model/basic_types.py`
  - Logic solver (`basic_rule` + `subset_rule` + `constraint_rule`, a CSP enumeration over the frontier): `src/minesweeper/solver/logic_solver.py`, `src/minesweeper/solver/rules.py`, `src/minesweeper/solver/solve_result.py`
  - Uniform sampling baseline: `src/minesweeper/ea/uniform_sampling.py`
  - Method A, direct-encoding GA: `src/minesweeper/ea/direct_ga.py` (`direct_ga(...)` returns a `GAResult` with the best-so-far `curve` and per-generation best/mean; operators `mutate`, `crossover`, `tournament`)
  - Method B, incremental NEAT generator: `src/minesweeper/ea/neat_generator.py` + `neat_config.txt` (`neat_generator(...)` returns a `NeatResult`; `generate_boards(genome, config, ...)` streams test boards; genome fitness = mean solver fitness × `diversity` of its boards, which stops it collapsing to one fixed easy board). Tests: `tests/minesweeper/test_neat_generator.py`
  - Experiment runner: `examples/minesweeper/run_experiments.py` (+ helpers `src/minesweeper/experiments.py`: `run_seed`, `paired_test`). Writes CSVs, `summary.txt` and plots to a new `results/<YYYY-MM-DD_HH-MM-SS>/` folder per run. Defaults: 9x9/10 mines budget 600 and 16x16/40 mines budget 1500, 30 paired seeds, 200 test boards. `--quick` for a smoke test.
  - Random-board baseline script: `examples/minesweeper/random_baseline.py`
  - Docs: `docs/README.md` (implementation notes), `docs/MINESWEEPER_INTRO.md` (illustrated intro) and `examples/minesweeper/generate_docs_images.py`
  - Unit tests: `tests/minesweeper/` (`uv run pytest`: 45 passed; `uv run mypy` and `uv run ruff check .` pass)
  - Evaluation objectives and solver replay: `src/minesweeper/ea/evaluation.py` (`solver_fitness` default, `difficulty_score`, `target_difficulty(target)`, `play`, `stuck_frontier`). Every method takes `score=`; the default reproduces the original results exactly. `direct_ga(..., guided_rate=...)` moves mines on the solver's stuck frontier (default `0.0` = plain random mutation). `safe_zone_boards(...)` in `uniform_sampling.py` is the control baseline (random boards with no mine near the start).
  - Project plan in `minesweeper_introduction.md` - lock in **NEAT (`neat-python`)** for Method B and a **budget-matched Uniform Sampling** baseline. 

## Constraints & Tooling
- Python `>=3.14` managed via `uv` (`uv run <cmd>`).
- Strict typing & linting configured in `pyproject.toml`:
  - `uv run mypy` (`disallow_untyped_defs = true`, `disallow_incomplete_defs = true`)
  - `uv run ruff check .` (`extend-select = ["I"]`)
  - `uv run pytest`
- Key existing APIs:
  - `Board(rows, cols, mines, start=None)` and `Board.random(rows, cols, n_mines, rng, start=None)` in `src/minesweeper/model/board.py`
  - `solve(board: Board) -> SolveResult` in `src/minesweeper/solver/logic_solver.py`
  - `SolveResult(solved: bool, fitness: float, opened: int, steps: dict[str, int])` (`steps` keys: `"basic"`, `"subset"`, `"constraint"`)

---

## Tasks to Complete

### 1. [DONE] Add Dependencies
- `neat-python` is in `pyproject.toml`; verified it installs and imports cleanly on Python 3.14.
- *(Fallback if `neat-python` has Python 3.14 compatibility issues or stalls in evolution: implement Method B as a fixed-topology classical MLP evolved with GA/ES using `numpy`, which is already installed.)*

### 2. [DONE] Implement Uniform Sampling Baseline (Budget-Matched)
- Implemented in `src/minesweeper/ea/uniform_sampling.py`: `uniform_sampling(rows, cols, n_mines, budget, rng)` spends exactly `budget` `solve()` calls and returns a `SamplingResult` (`best_board`, `best_fitness`, per-evaluation best-so-far `curve`); `random_boards(...)` is the endless test-set generator. Tests in `tests/minesweeper/test_uniform_sampling.py`.

### 3. [DONE] Implement Method A — Direct Encoding GA
- Create `src/minesweeper/ea/direct_ga.py`:
  - **Individual:** fixed-count set/tuple of `n_mines` coordinates (`Cell = tuple[int, int]`), never containing `board.start`.
  - **Mutation:** move one (or more) mine(s) to a free non-start cell.
  - **Crossover:** combine mine positions from two parents and repair to exact `n_mines` count.
  - **Selection:** tournament selection + elitism.
  - **Budget tracking:** count every `solve(board)` call and stop at the exact shared evaluation budget; record per-generation best/mean fitness.

### 4. [DONE] Implement Method B — NEAT Neural-Network Generator 
- Create `src/minesweeper/ea/neat_generator.py` and a NEAT config file (e.g. `src/minesweeper/ea/neat_config.txt`):
  - **Incremental generation:** the network places **one mine per call** (predicting all mines at once is too hard). Call it `n_mines` times, adding the argmax cell each time, then construct the `Board`.
  - **Inputs per cell:** normalized `(r / (rows - 1), c / (cols - 1))`, normalized distance to `board.start`, whether a mine is already placed there, number of placed mines among its neighbours, `placed / n_mines`, and a per-board noise/seed feature so one network can generate diverse boards.
  - **Output:** mine score per free cell (excluding `board.start` and already placed mines); the highest-scoring cell becomes the next mine.
  - **Fitness:** average `solve(board).fitness` over `k` generated boards per genome, respecting the exact same total `solve()` evaluation budget.
  - Expose a way to sample `N` newly generated test boards from the best evolved network.

### 5. [DONE] Implement Experiment Runner & Statistical Analysis
- Create `examples/minesweeper/run_experiments.py` (and shared helpers if needed):
  - Run **>= 30 independent paired seeds** on `9x9` with `10` mines (and optionally `16x16` with `40` mines) with the **exact same `solve()` budget** for:
    1. Uniform sampling
    2. Direct GA (Method A)
    3. NEAT generator (Method B)
  - Evaluate:
    - **Solvable-rate** on newly generated test boards (e.g. 200 per run) — comparing NEAT vs Uniform Sampling.
    - **Search efficiency** (best fitness / solvable board found within budget).
    - **Generation time** and **learning curves** (best fitness vs evaluations).
  - Run paired statistical tests (`scipy.stats`):
    - **Paired sign test**
    - **Wilcoxon signed-rank test**
    - Report p-values for: NEAT vs Uniform Sampling, Direct GA vs Uniform Sampling, Direct GA vs NEAT.
  - Save summary plots with `matplotlib` (learning curves, solvable-rate comparison).

### 6. [DONE] Implement Visual Demo
- Implemented in `examples/minesweeper/demo.py`: evolves a board with the direct GA, then steps the logic solver through it one deduction step per frame (click/key to advance; `--save demo.gif` writes an animation, `--no-show` is a headless smoke test).

### 7. [DONE] Tests, Checks & Documentation
- Add unit tests in `tests/minesweeper/` covering:
  - Direct GA operators (valid mine count, `board.start` never mined, budget respected).
  - NEAT generator board construction (valid mine count, `board.start` never mined).
  - Statistical test / experiment helper functions.
- Run and verify all pass:
  - `uv run pytest`
  - `uv run mypy`
  - `uv run ruff check .`
- Checkboxes updated in `README.md` (Status) and Section 7 of `minesweeper_introduction.md`.

### 8. Open items
- **Report the control baseline next to NEAT.** On the committed runs a random board with no mine within one cell of the start is already solvable on about 78-82% of 9x9 and about 62% of 16x16 boards, as much as NEAT (70% / 61%). Add it to `run_experiments.py` (use `safe_zone_boards`).
- **Best fitness within budget saturates** at 1.0 for every method (a solvable board is found in about 3-7 evaluations), so those paired tests are all ties. Use the difficulty objectives for comparisons that can show a difference.
- **Bonus (4.8) experiment:** compare uniform sampling, GA and NEAT with `score=difficulty_score` or `score=target_difficulty(t)` on paired seeds and check that harder targets really need more subset/constraint steps. A hard target (for example `0.8`) separates GA from uniform sampling; an easy one is hit by every method.
- **Optional extensions (plan #BON1-#BON3):** novelty search, NSGA-II, coevolution.

## 9. Difficulty experiment (done)
`examples/minesweeper/run_difficulty.py` is the bonus experiment: it compares uniform sampling, the direct GA, the guided GA and NEAT under `difficulty_score` on paired seeds, and compares test boards from uniform sampling, the safe-zone control and the NEAT generator (solvable share and solvable-and-hard share). Budgets: 9x9 600, 16x16 400. Options: `--seeds 30 --workers 2 --test-boards 100 --sizes 9|16|both --quick --out results`. Output: `summary.txt`, per-setting CSV and PNG in `<out>/<timestamp>_difficulty/`. Main finding (30 seeds): the direct GA beats uniform sampling on 30/30 (9x9) and 29/30 (16x16) seeds; guided mutation and NEAT add nothing measurable; the safe-zone control matches NEAT on solvable-and-hard share.
