import random
from collections.abc import Iterator
from dataclasses import dataclass

from minesweeper.ea.evaluation import Score, solver_fitness
from minesweeper.model.basic_types import Cell
from minesweeper.model.board import Board, product_cells
from minesweeper.solver.logic_solver import solve


@dataclass
class SamplingResult:
    """
    The outcome of a budget-limited uniform sampling run.

    :param best_board: The board with the highest fitness found.
    :type best_board: Board
    :param best_fitness: The fitness of ``best_board``.
    :type best_fitness: float
    :param curve: The best fitness so far after each ``solve()`` evaluation.
    :type curve: list[float]
    """

    best_board: Board
    best_fitness: float
    curve: list[float]

    @property
    def evaluations(self) -> int:
        return len(self.curve)


def uniform_sampling(
    rows: int,
    cols: int,
    n_mines: int,
    budget: int,
    rng: random.Random,
    start: tuple[int, int] | None = None,
    score: Score = solver_fitness,
) -> SamplingResult:
    """
    Sample ``budget`` boards uniformly at random and keep the best one.

    Every sampled board costs exactly one ``solve()`` call, so the budget is
    directly comparable with the evolutionary methods. ``score`` turns a solver
    run into the number to maximise (solver fitness by default).
    """
    if budget < 1:
        raise ValueError("budget must be at least 1")
    best_board: Board | None = None
    best_fitness = -1.0
    curve: list[float] = []
    for _ in range(budget):
        board = Board.random(rows, cols, n_mines, rng, start)
        fitness = score(solve(board))
        if fitness > best_fitness:
            best_board, best_fitness = board, fitness
        curve.append(best_fitness)
    assert best_board is not None
    return SamplingResult(best_board, best_fitness, curve)


def random_boards(
    rows: int,
    cols: int,
    n_mines: int,
    rng: random.Random,
    start: tuple[int, int] | None = None,
) -> Iterator[Board]:
    """
    An endless stream of uniformly random boards, used as the test-set
    generator of the baseline.
    """
    while True:
        yield Board.random(rows, cols, n_mines, rng, start)


def safe_zone_boards(
    rows: int,
    cols: int,
    n_mines: int,
    rng: random.Random,
    start: Cell | None = None,
    radius: int = 1,
) -> Iterator[Board]:
    """
    An endless stream of random boards with no mine within ``radius`` cells
    (Chebyshev distance) of the start, like the classic Minesweeper opening.

    This is the control baseline: it shows how much of an evolved generator's
    solvable rate is explained by simply keeping mines away from the start.
    """
    start = start if start is not None else (rows // 2, cols // 2)
    free = [
        cell
        for cell in product_cells(rows, cols)
        if max(abs(cell[0] - start[0]), abs(cell[1] - start[1])) > radius
    ]
    if len(free) < n_mines:
        raise ValueError("not enough cells outside the safe zone for the mines")
    while True:
        yield Board(rows, cols, rng.sample(free, n_mines), start)
