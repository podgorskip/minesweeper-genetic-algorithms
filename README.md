# Evolving Solvable Minesweeper Boards

Minesweeper boards generated at random often force the player to guess. The goal of this project is to use evolutionary algorithms to generate boards that can be solved by pure logic, and to compare two ways of doing it: evolving the board directly and evolving a neural-network generator of boards. See `minesweeper_introduction.md` for the full plan and `NEXT_STEPS.md` for the current status.

New to Minesweeper? Start with the illustrated introduction in `docs/MINESWEEPER_INTRO.md`. For how the code works, see `docs/README.md`.

## Structure

  * `docs` - illustrated explanation of the game and the solver in `MINESWEEPER_INTRO.md` (images regenerated with `uv run examples/minesweeper/generate_docs_images.py`) and the implementation notes in `README.md`,
  * `src/minesweeper/model` - the board and the game rules,
  * `src/minesweeper/solver` - the logic solver (the fitness judge): the basic, subset and constraint (CSP) rules,
  * `src/minesweeper/ea` - uniform sampling baseline (plus the safe-zone control), direct-encoding GA, the NEAT generator and `evaluation.py` (objectives such as solver fitness and difficulty, and the solver replay used by guided mutation),
  * `src/minesweeper/experiments.py` - paired runs and statistical tests,
  * `tests` - unit tests,
  * `examples` - runnable experiments, their saved `results/` and the visual demo.

## Status

- [x] Board, game rules and logic solver (basic, subset and constraint rules)
- [x] Budget-matched uniform sampling baseline (and a safe-zone control baseline)
- [x] Method A: direct-encoding GA (optional frontier-guided mutation)
- [x] Method B: NEAT generator
- [x] Experiment runner with paired sign and Wilcoxon tests
- [x] Visual demo
- [x] Bonus: difficulty objectives (`difficulty_score`, `target_difficulty`)
- [x] Unit tests, mypy and ruff clean
- [ ] Optional extensions: novelty search, NSGA-II, coevolution

## Usage

Refer to the `examples/` directory for examples of the API.

The project depends on a fairly recent Python interpreter (version >= `3.14` is required). All dependencies are listed in `pyproject.toml`. Use [uv](https://docs.astral.sh/uv/) to manage the Python version and dependencies automatically.

Short reminder:
- `uv run <command>` will run `<command>` within the correct environment;
- alternatively: `uv sync` will synchronize the environment and then `source .venv/bin/activate` will activate the Python environment.

## Unit Tests

The `tests` folder contains unit tests written using `pytest`.
Run them via `uv run pytest`.
