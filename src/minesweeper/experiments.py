import random
import time
from dataclasses import dataclass
from itertools import islice

from scipy import stats

from minesweeper.ea.direct_ga import direct_ga
from minesweeper.ea.neat_generator import generate_boards, neat_generator
from minesweeper.ea.uniform_sampling import random_boards, uniform_sampling
from minesweeper.model.board import Board
from minesweeper.solver.logic_solver import solve

METHODS = ("uniform", "ga", "neat")


@dataclass(frozen=True)
class Setting:
    """
    One experimental setting: the board and the shared ``solve()`` budget.
    """

    rows: int
    cols: int
    mines: int
    budget: int
    test_boards: int = 200

    @property
    def name(self) -> str:
        return f"{self.rows}x{self.cols}_{self.mines}mines"


@dataclass
class Run:
    """
    The outcome of one method on one seed.

    :param best_fitness: The best single-board fitness found within the budget.
    :type best_fitness: float
    :param evals_to_solvable: The ``solve()`` calls spent before the first solvable
        board, or ``budget + 1`` if none was found.
    :type evals_to_solvable: int
    :param curve: The best fitness so far after each ``solve()`` call.
    :type curve: list[float]
    :param solvable_rate: The share of newly generated test boards that are
        solvable, or ``None`` for GA, which only returns one board.
    :type solvable_rate: float | None
    :param search_time: Seconds spent on the evolutionary search.
    :type search_time: float
    :param time_per_board: Seconds to generate (not solve) one test board,
        or ``None`` for GA.
    :type time_per_board: float | None
    """

    best_fitness: float
    evals_to_solvable: int
    curve: list[float]
    solvable_rate: float | None
    search_time: float
    time_per_board: float | None


def _evals_to_solvable(curve: list[float], budget: int) -> int:
    return next((i + 1 for i, f in enumerate(curve) if f == 1.0), budget + 1)


def _solvable_rate(boards: list[Board]) -> float:
    return sum(solve(b).solved for b in boards) / len(boards)


def run_seed(setting: Setting, seed: int) -> dict[str, Run]:
    """
    Run every method on one seed with the same budget. Each method gets its own
    random stream derived from the seed, so the runs are paired by seed.
    """
    s = setting
    start = time.perf_counter()
    uni = uniform_sampling(
        s.rows, s.cols, s.mines, s.budget, random.Random(f"uniform-{seed}")
    )
    uni_time = time.perf_counter() - start
    stream = random_boards(
        s.rows, s.cols, s.mines, random.Random(f"uniform-test-{seed}")
    )
    start = time.perf_counter()
    uni_boards = list(islice(stream, s.test_boards))
    uni_gen = (time.perf_counter() - start) / s.test_boards

    start = time.perf_counter()
    ga = direct_ga(s.rows, s.cols, s.mines, s.budget, random.Random(f"ga-{seed}"))
    ga_time = time.perf_counter() - start

    start = time.perf_counter()
    neat_run = neat_generator(
        s.rows, s.cols, s.mines, s.budget, random.Random(f"neat-{seed}")
    )
    neat_time = time.perf_counter() - start
    stream = generate_boards(
        neat_run.best_genome,
        neat_run.config,
        s.rows,
        s.cols,
        s.mines,
        random.Random(f"neat-test-{seed}"),
    )
    start = time.perf_counter()
    neat_boards = list(islice(stream, s.test_boards))
    neat_gen = (time.perf_counter() - start) / s.test_boards

    return {
        "uniform": Run(
            uni.best_fitness,
            _evals_to_solvable(uni.curve, s.budget),
            uni.curve,
            _solvable_rate(uni_boards),
            uni_time,
            uni_gen,
        ),
        "ga": Run(
            ga.best_fitness,
            _evals_to_solvable(ga.curve, s.budget),
            ga.curve,
            None,
            ga_time,
            None,
        ),
        "neat": Run(
            neat_run.best_fitness,
            _evals_to_solvable(neat_run.curve, s.budget),
            neat_run.curve,
            _solvable_rate(neat_boards),
            neat_time,
            neat_gen,
        ),
    }


@dataclass
class PairedTest:
    """
    A paired comparison ``a`` against ``b`` over the same seeds.

    :param wins: Seeds where ``a`` is larger.
    :param losses: Seeds where ``b`` is larger.
    :param ties: Seeds with equal values (ignored by the sign test).
    :param sign_p: Two-sided p-value of the paired sign test.
    :param wilcoxon_p: Two-sided p-value of the Wilcoxon signed-rank test,
        or ``nan`` when all differences are zero.
    :param mean_diff: The mean of ``a - b``.
    """

    wins: int
    losses: int
    ties: int
    sign_p: float
    wilcoxon_p: float
    mean_diff: float


def paired_test(a: list[float], b: list[float]) -> PairedTest:
    if len(a) != len(b):
        raise ValueError("samples must be paired")
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    wins = sum(d > 0 for d in diffs)
    losses = sum(d < 0 for d in diffs)
    ties = len(diffs) - wins - losses
    sign_p = (
        float(stats.binomtest(wins, wins + losses, 0.5).pvalue)
        if wins + losses
        else 1.0
    )
    wilcoxon_p = (
        float("nan") if ties == len(diffs) else float(stats.wilcoxon(diffs).pvalue)
    )
    return PairedTest(wins, losses, ties, sign_p, wilcoxon_p, sum(diffs) / len(diffs))
