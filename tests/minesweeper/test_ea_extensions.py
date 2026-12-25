import random
from itertools import islice

import pytest

from minesweeper.ea.direct_ga import direct_ga, guided_mutate
from minesweeper.ea.evaluation import (
    difficulty_score,
    play,
    solver_fitness,
    stuck_frontier,
    target_difficulty,
)
from minesweeper.ea.neat_generator import neat_generator
from minesweeper.ea.uniform_sampling import safe_zone_boards, uniform_sampling
from minesweeper.model.board import Board, product_cells
from minesweeper.solver.logic_solver import solve
from minesweeper.solver.solve_result import SolveResult

START = (4, 4)
FREE = [cell for cell in product_cells(9, 9) if cell != START]


def test_play_matches_solve_on_random_boards() -> None:
    rng = random.Random(0)
    for _ in range(60):
        board = Board.random(9, 9, 10, rng)
        result, game = play(board)
        assert result == solve(board)
        assert game.won == result.solved


def test_stuck_frontier_is_empty_when_solved_and_hidden_otherwise() -> None:
    rng = random.Random(1)
    seen_solved = seen_stuck = False
    for _ in range(80):
        result, game = play(Board.random(9, 9, 10, rng))
        frontier = stuck_frontier(game)
        if result.solved:
            seen_solved = True
            assert not frontier
        else:
            seen_stuck = True
            assert frontier
            assert not frontier & game.revealed
    assert seen_solved and seen_stuck


def test_difficulty_score_ranks_unsolved_below_easy_below_hard() -> None:
    unsolved = SolveResult(False, 0.9, 40, {"basic": 5, "subset": 9, "constraint": 9})
    easy = SolveResult(True, 1.0, 71, {"basic": 9, "subset": 0, "constraint": 0})
    medium = SolveResult(True, 1.0, 71, {"basic": 9, "subset": 2, "constraint": 0})
    hard = SolveResult(True, 1.0, 71, {"basic": 9, "subset": 2, "constraint": 3})
    scores = [difficulty_score(r) for r in (unsolved, easy, medium, hard)]
    assert scores == sorted(scores)
    assert scores[0] < 1.0 <= scores[1] < scores[2] < scores[3] < 2.0
    assert solver_fitness(easy) == 1.0


def test_guided_mutation_moves_a_frontier_mine() -> None:
    rng = random.Random(2)
    parent = frozenset(rng.sample(FREE, 10))
    suspect = min(parent)
    for _ in range(30):
        child = guided_mutate(parent, frozenset({suspect}), FREE, rng)
        assert len(child) == 10
        assert START not in child
        assert suspect not in child
        assert len(child & parent) == 9


def test_guided_mutation_without_suspects_moves_any_mine() -> None:
    rng = random.Random(3)
    parent = frozenset(rng.sample(FREE, 10))
    child = guided_mutate(parent, frozenset(), FREE, rng, 2)
    assert len(child) == 10
    assert child != parent


def test_guided_ga_respects_budget_and_is_reproducible() -> None:
    for budget in (1, 40, 97):
        result = direct_ga(
            9, 9, 10, budget, random.Random(0), pop_size=15, guided_rate=0.5
        )
        assert result.evaluations == budget
    a = direct_ga(9, 9, 10, 80, random.Random(4), pop_size=15, guided_rate=0.5)
    b = direct_ga(9, 9, 10, 80, random.Random(4), pop_size=15, guided_rate=0.5)
    assert a.best_board.mines == b.best_board.mines


def test_default_ga_is_unchanged_by_the_new_options() -> None:
    a = direct_ga(9, 9, 10, 80, random.Random(5), pop_size=20)
    b = direct_ga(
        9,
        9,
        10,
        80,
        random.Random(5),
        pop_size=20,
        guided_rate=0.0,
        score=solver_fitness,
    )
    assert a.best_board.mines == b.best_board.mines
    assert a.curve == b.curve


def test_methods_accept_the_difficulty_score() -> None:
    rng = random.Random(6)
    uni = uniform_sampling(9, 9, 10, 40, rng, score=difficulty_score)
    ga = direct_ga(9, 9, 10, 60, random.Random(6), pop_size=15, score=difficulty_score)
    neat = neat_generator(
        9, 9, 10, 30, random.Random(6), pop_size=6, score=difficulty_score
    )
    for result in (uni, ga, neat):
        assert result.curve == sorted(result.curve)
        assert result.best_fitness == result.curve[-1]
        assert 0.0 <= result.best_fitness < 2.0
        assert difficulty_score(solve(result.best_board)) == result.best_fitness


def test_safe_zone_boards_keep_mines_away_from_the_start() -> None:
    rng = random.Random(7)
    for board in islice(safe_zone_boards(9, 9, 10, rng, radius=1), 30):
        assert len(board.mines) == 10
        assert all(
            max(abs(r - board.start[0]), abs(c - board.start[1])) > 1
            for r, c in board.mines
        )
        assert solve(board).steps  # plays like any other board


def test_target_difficulty_prefers_boards_close_to_the_target() -> None:
    def solved(subset: int) -> SolveResult:
        return SolveResult(
            True, 1.0, 71, {"basic": 9, "subset": subset, "constraint": 0}
        )

    unsolved = SolveResult(False, 0.9, 40, {"basic": 5, "subset": 9, "constraint": 9})
    target = target_difficulty(0.5)  # hardness 0.5 means two subset steps
    assert target(solved(2)) == 2.0
    assert target(solved(2)) > target(solved(0)) > target(unsolved)
    assert target(solved(2)) > target(solved(9))
    assert target(unsolved) == unsolved.fitness
    with pytest.raises(ValueError):
        target_difficulty(1.0)


def test_ga_can_aim_at_a_target_difficulty() -> None:
    score = target_difficulty(0.5)
    result = direct_ga(9, 9, 10, 120, random.Random(8), pop_size=15, score=score)
    assert score(solve(result.best_board)) == result.best_fitness
