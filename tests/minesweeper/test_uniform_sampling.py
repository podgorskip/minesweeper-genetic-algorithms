import random
from itertools import islice

from minesweeper.ea.uniform_sampling import random_boards, uniform_sampling
from minesweeper.solver.logic_solver import solve


def test_uses_exactly_the_budget() -> None:
    result = uniform_sampling(9, 9, 10, 25, random.Random(0))
    assert result.evaluations == 25


def test_curve_is_non_decreasing_and_matches_best() -> None:
    result = uniform_sampling(9, 9, 10, 40, random.Random(1))
    assert result.curve == sorted(result.curve)
    assert result.curve[-1] == result.best_fitness
    assert solve(result.best_board).fitness == result.best_fitness


def test_is_reproducible_for_a_seed() -> None:
    a = uniform_sampling(9, 9, 10, 10, random.Random(7))
    b = uniform_sampling(9, 9, 10, 10, random.Random(7))
    assert a.best_board.mines == b.best_board.mines


def test_random_boards_are_valid() -> None:
    for board in islice(random_boards(9, 9, 10, random.Random(2)), 5):
        assert len(board.mines) == 10
        assert board.start not in board.mines
