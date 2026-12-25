# Implementation notes

How the code is put together. For an introduction to Minesweeper and the solver's rules, read `MINESWEEPER_INTRO.md` in this folder first.

## The idea

A board is **solvable** if the logic solver can open every safe cell without guessing. The solver is the **fitness function**: `solve(board).fitness` is the fraction of safe cells it opened (1.0 means solvable). Every method below searches for boards with high fitness, and every call to `solve()` counts against a shared **evaluation budget**, so the methods are compared fairly.

```
 generator (random / GA / NEAT)  ->  Board  ->  solve()  ->  fitness
```

## Modules

| Path | Role |
|---|---|
| `src/minesweeper/model/board.py` | `Board`: size, mines, start cell, neighbour counts. Immutable. `Board.random(...)` places mines uniformly, never on the start cell. |
| `src/minesweeper/model/game.py` | `Game`: revealed/flagged cells, flood fill on zeros, `won`. |
| `src/minesweeper/solver/rules.py` | The three deduction rules. |
| `src/minesweeper/solver/logic_solver.py` | `solve(board) -> SolveResult`. |
| `src/minesweeper/ea/evaluation.py` | Objectives (`solver_fitness`, `difficulty_score`, `target_difficulty`) and `play` / `stuck_frontier`, a solver replay that also returns where the solver got stuck. |
| `src/minesweeper/ea/uniform_sampling.py` | Baseline: random boards, keep the best. `safe_zone_boards` is the control baseline. |
| `src/minesweeper/ea/direct_ga.py` | Method A: GA over mine positions. |
| `src/minesweeper/ea/neat_generator.py`, `neat_config.txt` | Method B: NEAT network that places mines. |
| `src/minesweeper/experiments.py` | `run_seed`, `paired_test`: one paired run and the statistics. |
| `examples/minesweeper/` | Runnable scripts (see below). |

## The logic solver

`solve()` reveals the start cell, then repeats: try the cheapest rule, and only if it finds nothing try the next one. It stops when the board is won or no rule finds a move. A cell that is not provably safe is never opened, so the solver **never guesses**.

1. **`basic_rule`**: for each revealed number, count the mines still missing (number minus flagged neighbours). If 0, every hidden neighbour is safe. If it equals the number of hidden neighbours, they are all mines.
2. **`subset_rule`**: if the hidden neighbours of number A are a subset of those of number B, the cells in B but not in A hold exactly `missing(B) - missing(A)` mines (all safe if 0, all mines if equal to the count).
3. **`constraint_rule`**: a constraint satisfaction problem. Constraints that share hidden cells are grouped into components, and a backtracking search enumerates every mine placement consistent with the numbers. A cell that is a mine in all placements is a mine, and a cell that is a mine in none is safe. Components larger than `MAX_COMPONENT_SIZE` (30 cells) are skipped, and the total mine count is ignored, so the rule only deduces what is certain.

`SolveResult.steps` records how many steps each rule made.

## Evaluation budget

Each method is given the same number of `solve()` calls and stops at exactly that number. Every method records a `curve`: the best fitness found so far after each call. Curves are what the learning-curve plots show.

## Baseline: uniform sampling

`uniform_sampling(rows, cols, n_mines, budget, rng)` generates `budget` random boards and keeps the best. `random_boards(...)` is an endless stream of random boards, used as the test set.

`safe_zone_boards(rows, cols, n_mines, rng, radius=1)` is a **control baseline**: random boards with no mine within `radius` cells of the start, like the classic opening. It shows how much of a generator's solvable rate is explained by simply keeping mines away from the start.

## Objectives

Every method takes a `score` function that turns one `SolveResult` into the number to maximise. The default, `solver_fitness`, is the fraction of safe cells opened (1.0 = solvable). For the difficulty bonus:

- `difficulty_score`: unsolvable boards keep their fitness (below 1); a solvable board scores `1 + hardness`, where `hardness = h / (h + 2)` and `h = subset steps + 2 * constraint steps` (the basic rule is free). Harder solvable boards rank higher.
- `target_difficulty(t)`: a solvable board scores `2 - |hardness - t|`, so boards closest to the chosen hardness rank highest.

The curves and `best_fitness` of a run are then in the units of the chosen score.

## Method A: direct-encoding GA

- **Individual:** a `frozenset` of exactly `n_mines` cells, never containing the start cell.
- **Mutation:** moves `mutation_moves` mines to free, unmined cells.
- **Crossover:** keeps the mines both parents share and fills up to `n_mines` from the rest of either parent's mines.
- **Selection:** tournament selection (`tournament_size=3`) with elitism (`elite=2`). Elites keep their cached fitness, so they cost no evaluations.
- **Guided mutation (optional):** with `guided_rate > 0`, that share of mutations moves a mine that lies on the solver's *stuck frontier* (the hidden cells it could not decide when it stopped), recorded when the parent was evaluated. The default `0.0` is plain random mutation.
- **Defaults:** population 30, crossover rate 0.7, `guided_rate` 0.0.

## Method B: NEAT generator

Instead of evolving boards, NEAT evolves a **network that generates boards**, so one result can produce unlimited new boards.

- **Incremental placement:** the network places one mine per call. For each free cell it scores a feature vector, and the best-scoring cell becomes the next mine. This repeats `n_mines` times.
- **7 inputs per cell** (`cell_features`): normalised row and column, normalised distance to the start cell, whether a mine is already there, number of placed neighbouring mines / 8, placed mines / `n_mines`, and a per-board **noise** value that lets one network produce different boards.
- **Fitness:** the mean solver fitness of `boards_per_genome` (default 2) generated boards, multiplied by `diversity` of those boards (1 minus the mean share of mines two boards have in common). Without the diversity factor a network ignores the noise and always builds the same easy board.
- **Budget:** each genome costs `boards_per_genome` calls. When the budget runs out, an internal `_OutOfBudget` exception stops the NEAT loop.
- **Test boards:** `generate_boards(genome, config, ...)` streams new boards from the best genome.
- neat-python uses the global `random` module, so `neat_generator` seeds it from the given `rng` for reproducible runs.

## Experiments and statistics

`examples/minesweeper/run_experiments.py` runs all three methods with the same budget on paired seeds (each seed gives each method its own random stream) for 9x9/10 mines (budget 600) and 16x16/40 mines (budget 1500). Default: 30 seeds, 200 test boards per run.

`examples/minesweeper/run_difficulty.py` is the bonus experiment: it compares uniform sampling, the direct GA, the guided GA and NEAT under `difficulty_score` on paired seeds, and compares test boards from uniform sampling, the safe-zone control and the NEAT generator (solvable share and solvable-and-hard share). Budgets: 9x9 600, 16x16 400. Options: `--seeds 30 --workers 2 --test-boards 100 --sizes 9|16|both --quick --out results`. Output: `summary.txt`, per-setting CSV and PNG in `<out>/<timestamp>_difficulty/`. Main finding (30 seeds): the direct GA beats uniform sampling on 30/30 (9x9) and 29/30 (16x16) seeds; guided mutation and NEAT add nothing measurable; the safe-zone control matches NEAT on solvable-and-hard share.


Metrics: best fitness within budget, evaluations to the first solvable board, solvable rate on new test boards (uniform and NEAT only, since the GA returns one board), and generation time.

`paired_test(a, b)` reports wins/losses/ties, a two-sided **sign test** and a **Wilcoxon signed-rank test** (`scipy.stats`), for NEAT vs uniform, GA vs uniform and GA vs NEAT. Each run writes CSVs, `summary.txt` and plots to `results/<timestamp>/`.

## Visual demo

`examples/minesweeper/demo.py` evolves a board with the direct GA and replays the solver one step per frame (`solver_frames` repeats the rule order of `solve()`). Without `--save` it opens a window where a key or click advances a step.

```
uv run examples/minesweeper/demo.py --rows 16 --cols 16 --mines 40 --budget 1500 --seed 1 --save demo.gif
```

Options: `--rows --cols --mines --budget --seed --save --no-show`. A larger budget usually gives harder boards.

## Tests and checks

```
uv run pytest
uv run mypy
uv run ruff check .
```

Tests are in `tests/minesweeper/`, one file per module; `test_ea_extensions.py` covers the objectives, guided mutation and the control baseline.
