"""
Prints the best board found by a method and checks it with the solver.

Run: uv run verification/show_best_board.py [ga|uniform] [budget] [seed] [rows] [cols] [mines]
"""

import random
import sys

from minesweeper.ea.direct_ga import direct_ga
from minesweeper.ea.uniform_sampling import uniform_sampling
from minesweeper.solver.logic_solver import solve


def main() -> None:
    method = sys.argv[1] if len(sys.argv) > 1 else "ga"
    budget = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    rows, cols, mines = (
        (int(a) for a in sys.argv[4:7]) if len(sys.argv) > 6 else (12, 12, 30)
    )
    rng = random.Random(seed)
    if method == "ga":
        result = direct_ga(rows, cols, mines, budget, rng)
    elif method == "uniform":
        result = uniform_sampling(rows, cols, mines, budget, rng)
    else:
        raise SystemExit("method must be 'ga' or 'uniform'")
    board = result.best_board
    print(board)
    print(
        f"start={board.start} mines={len(board.mines)} evaluations={result.evaluations}"
    )
    print(solve(board))


if __name__ == "__main__":
    main()
