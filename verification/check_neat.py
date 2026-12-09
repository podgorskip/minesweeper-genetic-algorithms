"""
Does NEAT learn to generate solvable boards? Compares test boards from the
evolved network with uniformly random ones, and prints two of them.

Run: uv run verification/check_neat.py [budget] [seed] [rows] [cols] [mines] [n_test]
"""

import random
import statistics
import sys
from itertools import islice

from minesweeper.ea.neat_generator import diversity, generate_boards, neat_generator
from minesweeper.ea.uniform_sampling import random_boards
from minesweeper.solver.logic_solver import solve


def main() -> None:
    args = [int(a) for a in sys.argv[1:]]
    budget, seed, rows, cols, mines, n_test = (
        args + [1000, 0, 12, 12, 30, 50][len(args) :]
    )
    result = neat_generator(rows, cols, mines, budget, random.Random(seed))
    print(f"{rows}x{cols}, {mines} mines, budget {budget}, seed {seed}")
    print("gen best:", [round(x, 2) for x in result.best_per_generation])
    print("gen mean:", [round(x, 2) for x in result.mean_per_generation])
    neat_boards = list(
        islice(
            generate_boards(
                result.best_genome, result.config, rows, cols, mines, random.Random(1)
            ),
            n_test,
        )
    )
    uniform = list(islice(random_boards(rows, cols, mines, random.Random(1)), n_test))
    for name, boards in (("NEAT", neat_boards), ("uniform", uniform)):
        results = [solve(b) for b in boards]
        print(
            f"{name:8} solvable {sum(r.solved for r in results) / n_test:.0%}"
            f"  mean fitness {statistics.mean(r.fitness for r in results):.2f}"
            f"  diversity {diversity(boards[:10]):.2f}"
        )
    print()
    print(neat_boards[0])
    print()
    print(neat_boards[1])


if __name__ == "__main__":
    main()
