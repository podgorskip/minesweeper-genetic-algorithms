import random

from minesweeper.ea.direct_ga import crossover, direct_ga, mutate
from minesweeper.model.board import product_cells
from minesweeper.solver.logic_solver import solve

START = (4, 4)
FREE = [cell for cell in product_cells(9, 9) if cell != START]


def test_mutation_keeps_mine_count_and_start_free() -> None:
    rng = random.Random(0)
    parent = frozenset(rng.sample(FREE, 10))
    for moves in (1, 3):
        child = mutate(parent, FREE, rng, moves)
        assert len(child) == 10
        assert START not in child
        assert child != parent


def test_crossover_repairs_to_exact_mine_count() -> None:
    rng = random.Random(1)
    for _ in range(50):
        a = frozenset(rng.sample(FREE, 10))
        b = frozenset(rng.sample(FREE, 10))
        child = crossover(a, b, rng)
        assert len(child) == 10
        assert child <= a | b
        assert a & b <= child


def test_budget_is_respected_exactly() -> None:
    for budget in (1, 25, 100, 137):
        result = direct_ga(9, 9, 10, budget, random.Random(0), pop_size=20)
        assert result.evaluations == budget


def test_result_is_a_valid_board_with_matching_fitness() -> None:
    result = direct_ga(9, 9, 10, 150, random.Random(3), pop_size=20)
    assert len(result.best_board.mines) == 10
    assert result.best_board.start not in result.best_board.mines
    assert solve(result.best_board).fitness == result.best_fitness
    assert result.curve == sorted(result.curve)
    assert len(result.best_per_generation) == len(result.mean_per_generation)
    assert len(result.best_per_generation) >= 2


def test_is_reproducible_for_a_seed() -> None:
    a = direct_ga(9, 9, 10, 80, random.Random(5), pop_size=20)
    b = direct_ga(9, 9, 10, 80, random.Random(5), pop_size=20)
    assert a.best_board.mines == b.best_board.mines
