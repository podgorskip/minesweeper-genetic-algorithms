import random
from itertools import islice

import neat

from minesweeper.ea.neat_generator import (
    N_INPUTS,
    build_board,
    cell_features,
    diversity,
    generate_boards,
    load_config,
    neat_generator,
)
from minesweeper.model.board import Board
from minesweeper.solver.logic_solver import solve


def _random_net(seed: int) -> tuple[neat.nn.FeedForwardNetwork, neat.Config]:
    random.seed(seed)
    config = load_config(pop_size=5)
    genome = next(iter(neat.Population(config).population.values()))
    return neat.nn.FeedForwardNetwork.create(genome, config), config


def test_features_have_the_expected_size_and_range() -> None:
    features = cell_features((2, 3), {(2, 4), (0, 0)}, 9, 9, 10, (4, 4), 0.5)
    assert len(features) == N_INPUTS
    assert features[3] == 0.0  # no mine on the cell itself
    assert features[4] == 1 / 8  # one placed mine among the neighbours
    assert features[5] == 0.2  # 2 of 10 mines placed
    assert all(0.0 <= f <= 1.0 for f in features)


def test_build_board_has_exact_mine_count_and_free_start() -> None:
    net, _ = _random_net(0)
    rng = random.Random(0)
    for _ in range(5):
        board = build_board(net, 9, 9, 10, rng)
        assert len(board.mines) == 10
        assert board.start not in board.mines
        assert all(board.in_bounds(m) for m in board.mines)


def test_one_network_makes_different_boards() -> None:
    net, _ = _random_net(1)
    rng = random.Random(1)
    boards = {build_board(net, 9, 9, 10, rng).mines for _ in range(5)}
    assert len(boards) > 1


def test_budget_is_respected_exactly() -> None:
    for budget in (1, 7, 40, 61):
        result = neat_generator(9, 9, 10, budget, random.Random(0), pop_size=6)
        assert result.evaluations == budget


def test_result_is_consistent_and_generates_valid_boards() -> None:
    result = neat_generator(9, 9, 10, 60, random.Random(2), pop_size=6)
    assert solve(result.best_board).fitness == result.best_fitness
    assert result.curve == sorted(result.curve)
    assert len(result.best_per_generation) == len(result.mean_per_generation)
    boards = generate_boards(
        result.best_genome, result.config, 9, 9, 10, random.Random(3)
    )
    for board in islice(boards, 3):
        assert len(board.mines) == 10
        assert board.start not in board.mines


def test_is_reproducible_for_a_seed() -> None:
    a = neat_generator(9, 9, 10, 40, random.Random(5), pop_size=6)
    b = neat_generator(9, 9, 10, 40, random.Random(5), pop_size=6)
    assert a.best_board.mines == b.best_board.mines
    assert a.curve == b.curve


def test_diversity_of_identical_and_disjoint_boards() -> None:
    a = Board(5, 5, [(0, 0), (0, 1)])
    b = Board(5, 5, [(4, 4), (4, 3)])
    assert diversity([a, a]) == 0.0
    assert diversity([a, b]) == 1.0
    assert diversity([a]) == 1.0
