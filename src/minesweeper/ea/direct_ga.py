import random
from dataclasses import dataclass, field

from minesweeper.model.basic_types import Cell
from minesweeper.model.board import Board, product_cells
from minesweeper.solver.logic_solver import solve

Individual = frozenset[Cell]


@dataclass
class GAResult:
    """
    The outcome of a budget-limited direct-encoding GA run.

    :param best_board: The board with the highest fitness found.
    :type best_board: Board
    :param best_fitness: The fitness of ``best_board``.
    :type best_fitness: float
    :param curve: The best fitness so far after each ``solve()`` evaluation.
    :type curve: list[float]
    :param best_per_generation: The best fitness of each generation.
    :type best_per_generation: list[float]
    :param mean_per_generation: The mean fitness of each generation.
    :type mean_per_generation: list[float]
    """

    best_board: Board
    best_fitness: float
    curve: list[float]
    best_per_generation: list[float] = field(default_factory=list)
    mean_per_generation: list[float] = field(default_factory=list)

    @property
    def evaluations(self) -> int:
        return len(self.curve)


def random_individual(free: list[Cell], n_mines: int, rng: random.Random) -> Individual:
    return frozenset(rng.sample(free, n_mines))


def mutate(
    individual: Individual,
    free: list[Cell],
    rng: random.Random,
    n_moves: int = 1,
) -> Individual:
    """
    Move ``n_moves`` mines to random free cells that are not mined yet.
    """
    mines = set(individual)
    for _ in range(n_moves):
        mines.remove(rng.choice(sorted(mines)))
        mines.add(rng.choice([cell for cell in free if cell not in mines]))
    return frozenset(mines)


def crossover(a: Individual, b: Individual, rng: random.Random) -> Individual:
    """
    Keep the mines both parents share and fill up to ``len(a)`` mines
    from the remaining mines of either parent.
    """
    shared = a & b
    rest = sorted((a | b) - shared)
    return frozenset(shared | set(rng.sample(rest, len(a) - len(shared))))


def tournament(
    population: list[tuple[Individual, float]], size: int, rng: random.Random
) -> Individual:
    return max(rng.sample(population, size), key=lambda pair: pair[1])[0]


def direct_ga(
    rows: int,
    cols: int,
    n_mines: int,
    budget: int,
    rng: random.Random,
    start: Cell | None = None,
    pop_size: int = 30,
    tournament_size: int = 3,
    elite: int = 2,
    crossover_rate: float = 0.7,
    mutation_moves: int = 1,
) -> GAResult:
    """
    Evolve mine positions directly. Every new individual costs one ``solve()``
    call, and the run stops after exactly ``budget`` calls. Elites keep their
    cached fitness, so they cost nothing.
    """
    if budget < 1:
        raise ValueError("budget must be at least 1")
    start = start if start is not None else (rows // 2, cols // 2)
    free = [cell for cell in product_cells(rows, cols) if cell != start]
    curve: list[float] = []
    best: tuple[Individual, float] = (frozenset(), -1.0)
    result = GAResult(Board(rows, cols, [], start), -1.0, curve)

    def evaluate(individual: Individual) -> float:
        nonlocal best
        fitness = solve(Board(rows, cols, individual, start)).fitness
        if fitness > best[1]:
            best = (individual, fitness)
        curve.append(best[1])
        return fitness

    def record(population: list[tuple[Individual, float]]) -> None:
        scores = [fitness for _, fitness in population]
        result.best_per_generation.append(max(scores))
        result.mean_per_generation.append(sum(scores) / len(scores))

    population: list[tuple[Individual, float]] = []
    while len(population) < pop_size and len(curve) < budget:
        individual = random_individual(free, n_mines, rng)
        population.append((individual, evaluate(individual)))
    record(population)

    while len(curve) < budget:
        population.sort(key=lambda pair: pair[1], reverse=True)
        offspring = population[:elite]
        while len(offspring) < pop_size and len(curve) < budget:
            child = tournament(population, tournament_size, rng)
            if rng.random() < crossover_rate:
                child = crossover(
                    child, tournament(population, tournament_size, rng), rng
                )
            child = mutate(child, free, rng, mutation_moves)
            offspring.append((child, evaluate(child)))
        population = offspring
        record(population)

    result.best_board = Board(rows, cols, best[0], start)
    result.best_fitness = best[1]
    return result
