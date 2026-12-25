from collections.abc import Callable

from minesweeper.model.basic_types import Cell
from minesweeper.model.board import Board
from minesweeper.model.game import Game
from minesweeper.solver.rules import (
    basic_rule,
    constraint_rule,
    constraints,
    subset_rule,
)
from minesweeper.solver.solve_result import SolveResult

type Score = Callable[[SolveResult], float]
"""Turns one solver run into the number the evolutionary methods maximise."""


def solver_fitness(result: SolveResult) -> float:
    """
    The default objective: the fraction of safe cells opened without guessing,
    so ``1.0`` means the board is solvable by pure logic.
    """
    return result.fitness


def hardness(
    result: SolveResult,
    subset_weight: int = 1,
    constraint_weight: int = 2,
    scale: float = 2.0,
) -> float:
    """
    How hard a solved board was, in ``[0, 1)``: ``h / (h + scale)`` where ``h``
    is the weighted count of non-trivial deductions (subset and constraint
    steps; the basic rule is free). Diminishing returns keep it bounded.
    """
    hard = (
        subset_weight * result.steps["subset"]
        + constraint_weight * result.steps["constraint"]
    )
    return hard / (hard + scale)


def difficulty_score(result: SolveResult) -> float:
    """
    An objective for boards that are solvable *and* hard, in ``[0, 2)``.

    A board that is not solvable keeps its solver fitness, which is below 1. A
    solvable board scores ``1 + hardness``, so it always ranks above an
    unsolvable one and harder boards rank higher.
    """
    return 1.0 + hardness(result) if result.solved else result.fitness


def target_difficulty(target: float) -> Score:
    """
    An objective for boards that are solvable with a *chosen* hardness
    (``0 <= target < 1``, see ``hardness``): a solvable board scores
    ``1 + (1 - |hardness - target|)``, so the closer it is to the target the
    higher it ranks. Unsolvable boards keep their solver fitness.
    """
    if not 0.0 <= target < 1.0:
        raise ValueError("target must be in [0, 1)")

    def score(result: SolveResult) -> float:
        if not result.solved:
            return result.fitness
        return 2.0 - abs(hardness(result) - target)

    return score


def play(board: Board) -> tuple[SolveResult, Game]:
    """
    Run the logic solver exactly like ``solve`` does, but also return the final
    game state, so the cells where the solver got stuck can be inspected.
    """
    game = Game(board)
    steps = {"basic": 0, "subset": 0, "constraint": 0}
    game.reveal(board.start)
    while not game.won:
        rule = "basic"
        safe, mines = basic_rule(game)
        if not safe and not mines:
            rule = "subset"
            safe, mines = subset_rule(game)
        if not safe and not mines:
            rule = "constraint"
            safe, mines = constraint_rule(game)
        if not safe and not mines:
            break
        steps[rule] += 1
        game.flagged |= mines
        for cell in safe:
            game.reveal(cell)
    opened = len(game.revealed)
    return SolveResult(game.won, opened / board.n_safe, opened, steps), game


def stuck_frontier(game: Game) -> frozenset[Cell]:
    """
    The hidden cells that touch an opened number when the solver stopped: the
    region it could not decide. Empty if the board was solved.
    """
    if game.won:
        return frozenset()
    return frozenset().union(*(hidden for hidden, _ in constraints(game)))
