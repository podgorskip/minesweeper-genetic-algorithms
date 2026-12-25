import copy
import math
import random
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import neat

from minesweeper.ea.evaluation import Score, solver_fitness
from minesweeper.model.basic_types import Cell
from minesweeper.model.board import Board, product_cells
from minesweeper.solver.logic_solver import solve

CONFIG_PATH = Path(__file__).with_name("neat_config.txt")
N_INPUTS = 7


class _OutOfBudget(Exception):
    """Raised inside the NEAT loop once every ``solve()`` call is spent."""


@dataclass
class NeatResult:
    """
    The outcome of a budget-limited NEAT run.

    :param best_genome: The genome with the highest mean fitness over its boards.
    :type best_genome: neat.DefaultGenome
    :param config: The NEAT config the genome belongs to.
    :type config: neat.Config
    :param best_board: The single board with the highest fitness found.
    :type best_board: Board
    :param best_fitness: The fitness of ``best_board``.
    :type best_fitness: float
    :param curve: The best single-board fitness so far after each ``solve()`` call.
    :type curve: list[float]
    :param best_per_generation: The best genome fitness of each generation.
    :type best_per_generation: list[float]
    :param mean_per_generation: The mean genome fitness of each generation.
    :type mean_per_generation: list[float]
    """

    best_genome: neat.DefaultGenome
    config: neat.Config
    best_board: Board
    best_fitness: float
    curve: list[float]
    best_per_generation: list[float] = field(default_factory=list)
    mean_per_generation: list[float] = field(default_factory=list)

    @property
    def evaluations(self) -> int:
        return len(self.curve)


def load_config(pop_size: int | None = None) -> neat.Config:
    config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        str(CONFIG_PATH),
    )
    if pop_size is not None:
        config.pop_size = pop_size
    return config


def cell_features(
    cell: Cell,
    mines: set[Cell],
    rows: int,
    cols: int,
    n_mines: int,
    start: Cell,
    noise: float,
) -> list[float]:
    """
    The network input for one cell, given the mines placed so far.
    """
    r, c = cell
    max_dist = math.hypot(rows - 1, cols - 1)
    around = sum(
        (r + dr, c + dc) in mines
        for dr in (-1, 0, 1)
        for dc in (-1, 0, 1)
        if (dr, dc) != (0, 0)
    )
    return [
        r / (rows - 1),
        c / (cols - 1),
        math.hypot(r - start[0], c - start[1]) / max_dist,
        float(cell in mines),
        around / 8,
        len(mines) / n_mines,
        noise,
    ]


def build_board(
    net: neat.nn.FeedForwardNetwork,
    rows: int,
    cols: int,
    n_mines: int,
    rng: random.Random,
    start: Cell | None = None,
) -> Board:
    """
    Build a board by asking the network for one mine at a time: each call scores
    every free cell and the best-scoring cell becomes the next mine.

    Every cell gets one random noise value per board, so a single network can
    produce different boards.
    """
    start = start if start is not None else (rows // 2, cols // 2)
    free = [cell for cell in product_cells(rows, cols) if cell != start]
    noise = {cell: rng.random() for cell in free}
    mines: set[Cell] = set()
    for _ in range(n_mines):
        best_cell = max(
            (cell for cell in free if cell not in mines),
            key=lambda cell: net.activate(
                cell_features(cell, mines, rows, cols, n_mines, start, noise[cell])
            )[0],
        )
        mines.add(best_cell)
    return Board(rows, cols, mines, start)


def diversity(boards: list[Board]) -> float:
    """
    One minus the mean fraction of mines shared by each pair of boards, so
    identical boards score 0 and disjoint ones score 1.
    """
    pairs = [(a, b) for i, a in enumerate(boards) for b in boards[i + 1 :]]
    if not pairs:
        return 1.0
    shared = [len(a.mines & b.mines) / len(a.mines) for a, b in pairs]
    return 1.0 - sum(shared) / len(shared)


def generate_boards(
    genome: neat.DefaultGenome,
    config: neat.Config,
    rows: int,
    cols: int,
    n_mines: int,
    rng: random.Random,
    start: Cell | None = None,
) -> Iterator[Board]:
    """
    An endless stream of newly generated boards from an evolved genome, used as
    the test-set generator.
    """
    net = neat.nn.FeedForwardNetwork.create(genome, config)
    while True:
        yield build_board(net, rows, cols, n_mines, rng, start)


def neat_generator(
    rows: int,
    cols: int,
    n_mines: int,
    budget: int,
    rng: random.Random,
    start: Cell | None = None,
    pop_size: int | None = None,
    boards_per_genome: int = 2,
    score: Score = solver_fitness,
) -> NeatResult:
    """
    Evolve mine-placing networks with NEAT. A genome's fitness is the mean solver
    fitness of ``boards_per_genome`` boards it generates, so every genome costs
    that many ``solve()`` calls. The mean is multiplied by the diversity of those
    boards, otherwise a network that ignores the noise input and always builds
    the same easy board wins. ``score`` turns a solver run into the number to
    maximise (solver fitness by default). The run stops after exactly ``budget``
    calls.

    neat-python draws from the global ``random`` module, which is seeded from
    ``rng`` here to keep runs reproducible.
    """
    if budget < 1:
        raise ValueError("budget must be at least 1")
    start = start if start is not None else (rows // 2, cols // 2)
    config = load_config(pop_size)
    random.seed(rng.getrandbits(64))
    curve: list[float] = []
    best_genome: neat.DefaultGenome | None = None
    best_genome_fitness = -1.0
    best_board = Board(rows, cols, [], start)
    best_fitness = -1.0
    result = NeatResult(None, config, best_board, best_fitness, curve)

    def evaluate(
        genomes: list[tuple[int, neat.DefaultGenome]], config: neat.Config
    ) -> None:
        nonlocal best_genome, best_genome_fitness, best_board, best_fitness
        out_of_budget = False
        scored: list[float] = []
        for _, genome in genomes:
            genome.fitness = 0.0
            if out_of_budget:
                continue
            net = neat.nn.FeedForwardNetwork.create(genome, config)
            total = 0.0
            made: list[Board] = []
            for _ in range(boards_per_genome):
                if len(curve) >= budget:
                    out_of_budget = True
                    break
                board = build_board(net, rows, cols, n_mines, rng, start)
                fitness = score(solve(board))
                total += fitness
                made.append(board)
                if fitness > best_fitness:
                    best_board, best_fitness = board, fitness
                curve.append(best_fitness)
            else:
                genome.fitness = total / boards_per_genome * diversity(made)
                scored.append(genome.fitness)
                if genome.fitness > best_genome_fitness:
                    best_genome = copy.deepcopy(genome)
                    best_genome_fitness = genome.fitness
        if scored:
            result.best_per_generation.append(max(scored))
            result.mean_per_generation.append(sum(scored) / len(scored))
        if len(curve) >= budget:
            raise _OutOfBudget

    population = neat.Population(config)
    try:
        population.run(evaluate)
    except _OutOfBudget:
        pass

    if best_genome is None:
        best_genome = population.best_genome or next(
            iter(population.population.values())
        )
    result.best_genome = best_genome
    result.best_board = best_board
    result.best_fitness = best_fitness
    return result
