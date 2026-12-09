"""
Does the direct-encoding GA learn? Compares it with uniform sampling at a small budget.

Run: uv run verification/check_direct_ga.py [budget] [seeds] [rows] [cols] [mines]
The default 12x12 with 30 mines is hard enough (~3% of random boards are solvable)
for the GA and uniform sampling to differ. 9x9 with 10 mines is too easy.
"""

import random
import statistics
import sys

from minesweeper.ea.direct_ga import direct_ga
from minesweeper.ea.uniform_sampling import uniform_sampling


def main() -> None:
    budget = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    ROWS, COLS, MINES = (
        (int(a) for a in sys.argv[3:6]) if len(sys.argv) > 5 else (12, 12, 30)
    )
    ga = [direct_ga(ROWS, COLS, MINES, budget, random.Random(s)) for s in range(seeds)]
    us = [
        uniform_sampling(ROWS, COLS, MINES, budget, random.Random(s))
        for s in range(seeds)
    ]
    print(f"{ROWS}x{COLS}, {MINES} mines, budget {budget}, {seeds} seeds")
    print(
        f"GA      mean best fitness {statistics.mean(r.best_fitness for r in ga):.3f}"
        f"  solved {sum(r.best_fitness == 1.0 for r in ga)}/{seeds}"
    )
    print(
        f"uniform mean best fitness {statistics.mean(r.best_fitness for r in us):.3f}"
        f"  solved {sum(r.best_fitness == 1.0 for r in us)}/{seeds}"
    )
    first = ga[0]
    print(
        "GA seed 0, best per generation:",
        [round(x, 2) for x in first.best_per_generation],
    )
    print(
        "GA seed 0, mean per generation:",
        [round(x, 2) for x in first.mean_per_generation],
    )


if __name__ == "__main__":
    main()
