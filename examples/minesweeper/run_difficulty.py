"""
Bonus experiment (plan 4.8): boards that are solvable *and* hard.

Uniform sampling, the direct GA (plain and frontier-guided) and NEAT all maximise
``difficulty_score`` with the same ``solve()`` budget on paired seeds. Newly
generated boards from uniform sampling, the safe-zone control and the evolved NEAT
generator are then compared on the share that is solvable and the share that is
solvable and hard (hardness >= 0.5, i.e. difficulty score >= 1.5).

Run: uv run examples/minesweeper/run_difficulty.py [--seeds 30] [--workers 2]
     [--test-boards 100] [--sizes both] [--quick] [--out results]
Each run is saved in its own folder: <out>/<YYYY-MM-DD_HH-MM-SS>_difficulty/.
"""

import argparse
import csv
import random
import statistics
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from itertools import islice
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from minesweeper.ea.direct_ga import direct_ga
from minesweeper.ea.evaluation import difficulty_score, hardness
from minesweeper.ea.neat_generator import generate_boards, neat_generator
from minesweeper.ea.uniform_sampling import (
    random_boards,
    safe_zone_boards,
    uniform_sampling,
)
from minesweeper.experiments import Setting, paired_test
from minesweeper.model.board import Board
from minesweeper.solver.logic_solver import solve

SETTING_9 = Setting(9, 9, 10, 600)
SETTING_16 = Setting(16, 16, 40, 400)
SEARCH = ("uniform", "ga", "ga_guided", "neat")
SAMPLERS = ("uniform", "safe_zone", "neat")
LABELS = {
    "uniform": "uniform sampling",
    "ga": "direct GA",
    "ga_guided": "guided GA",
    "neat": "NEAT",
    "safe_zone": "safe-zone control",
}
HARD = 0.5
"""A solved board counts as hard when its hardness is at least this value."""
SEARCH_PAIRS = [
    ("ga", "uniform"),
    ("ga_guided", "ga"),
    ("neat", "uniform"),
    ("ga", "neat"),
]
SAMPLER_PAIRS = [("neat", "safe_zone"), ("neat", "uniform"), ("safe_zone", "uniform")]


@dataclass
class SeedResult:
    """
    One seed: the best difficulty score per search method, and the solvable and
    hard shares of the test boards per sampler.
    """

    best: dict[str, float]
    solvable: dict[str, float]
    hard: dict[str, float]


def shares(boards: list[Board]) -> tuple[float, float]:
    results = [solve(board) for board in boards]
    solvable = sum(r.solved for r in results) / len(results)
    hard = sum(r.solved and hardness(r) >= HARD for r in results) / len(results)
    return solvable, hard


def run_seed(setting: Setting, seed: int, test_boards: int) -> SeedResult:
    s = setting
    args = (s.rows, s.cols, s.mines)
    best = {
        "uniform": uniform_sampling(
            *args,
            s.budget,
            random.Random(f"uniform-{seed}"),
            score=difficulty_score,
        ).best_fitness,
        "ga": direct_ga(
            *args, s.budget, random.Random(f"ga-{seed}"), score=difficulty_score
        ).best_fitness,
        "ga_guided": direct_ga(
            *args,
            s.budget,
            random.Random(f"ga-{seed}"),
            score=difficulty_score,
            guided_rate=0.5,
        ).best_fitness,
    }
    neat_run = neat_generator(
        *args, s.budget, random.Random(f"neat-{seed}"), score=difficulty_score
    )
    best["neat"] = neat_run.best_fitness
    streams = {
        "uniform": random_boards(*args, random.Random(f"uniform-test-{seed}")),
        "safe_zone": safe_zone_boards(*args, random.Random(f"safe-test-{seed}")),
        "neat": generate_boards(
            neat_run.best_genome,
            neat_run.config,
            *args,
            random.Random(f"neat-test-{seed}"),
        ),
    }
    solvable: dict[str, float] = {}
    hard: dict[str, float] = {}
    for name, stream in streams.items():
        solvable[name], hard[name] = shares(list(islice(stream, test_boards)))
    return SeedResult(best, solvable, hard)


def _task(args: tuple[Setting, int, int]) -> SeedResult:
    return run_seed(*args)


def run_setting(
    setting: Setting, seeds: int, workers: int, test_boards: int
) -> list[SeedResult]:
    tasks = [(setting, seed, test_boards) for seed in range(seeds)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(tqdm(pool.map(_task, tasks), total=seeds, desc=setting.name))


def write_csv(setting: Setting, results: list[SeedResult], out: Path) -> None:
    with open(out / f"{setting.name}_difficulty_runs.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "name", "best_difficulty_score", "solvable", "hard"])
        for seed, r in enumerate(results):
            for m in SEARCH:
                writer.writerow([seed, m, r.best[m], "", ""])
            for m in SAMPLERS:
                writer.writerow([seed, m, "", r.solvable[m], r.hard[m]])


def _line(a: str, b: str, va: list[float], vb: list[float]) -> str:
    t = paired_test(va, vb)
    return (
        f"    {LABELS[a]} vs {LABELS[b]}: a>b {t.wins}, a<b {t.losses}, "
        f"ties {t.ties}, mean diff {t.mean_diff:+.3f}, "
        f"sign p={t.sign_p:.4g}, wilcoxon p={t.wilcoxon_p:.4g}"
    )


def report(setting: Setting, results: list[SeedResult], test_boards: int) -> str:
    lines = [
        (
            f"Setting: {setting.name}, budget {setting.budget}, {len(results)} paired "
            f"seeds, {test_boards} test boards (difficulty objective)"
        ),
        "",
        "Means over seeds:",
        "  best difficulty score within budget: "
        + ", ".join(
            f"{LABELS[m]} {statistics.mean(r.best[m] for r in results):.3f}"
            for m in SEARCH
        ),
    ]
    for m in SAMPLERS:
        lines.append(
            f"  new test boards, {LABELS[m]}: "
            f"solvable {statistics.mean(r.solvable[m] for r in results):.3f}, "
            f"solvable and hard {statistics.mean(r.hard[m] for r in results):.3f}"
        )
    lines += ["", "Paired tests (a vs b; two-sided p-values):"]
    lines.append("  best difficulty score within budget (higher is better)")
    for a, b in SEARCH_PAIRS:
        lines.append(
            _line(a, b, [r.best[a] for r in results], [r.best[b] for r in results])
        )
    for key, label in (
        ("solvable", "solvable rate"),
        ("hard", "share solvable and hard"),
    ):
        lines.append(f"  {label} on new test boards (higher is better)")
        for a, b in SAMPLER_PAIRS:
            va = [getattr(r, key)[a] for r in results]
            vb = [getattr(r, key)[b] for r in results]
            lines.append(_line(a, b, va, vb))
    return "\n".join(lines)


def plot(setting: Setting, results: list[SeedResult], out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.boxplot(
        [[r.best[m] for r in results] for m in SEARCH],
        tick_labels=[LABELS[m] for m in SEARCH],
    )
    ax1.set(
        ylabel="best difficulty score",
        title="Best board within the budget (1 = solvable, 2 = hardest)",
    )
    width = 0.38
    xs = range(len(SAMPLERS))
    for offset, key, label in (
        (-width / 2, "solvable", "solvable"),
        (width / 2, "hard", "solvable and hard"),
    ):
        means = [statistics.mean(getattr(r, key)[m] for r in results) for m in SAMPLERS]
        ax2.bar([x + offset for x in xs], means, width, label=label)
    ax2.set_xticks(list(xs), [LABELS[m] for m in SAMPLERS])
    ax2.set(ylabel="share of new test boards", title="Test boards")
    ax2.legend()
    fig.suptitle(
        f"{setting.rows}x{setting.cols}, {setting.mines} mines, budget {setting.budget}"
    )
    fig.tight_layout()
    fig.savefig(out / f"{setting.name}_difficulty.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--test-boards", type=int, default=100)
    parser.add_argument("--sizes", choices=("9", "16", "both"), default="both")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--quick", action="store_true", help="3 seeds, tiny budget")
    args = parser.parse_args()
    if args.quick:
        settings, seeds, test_boards = [Setting(9, 9, 10, 40)], 3, 20
    else:
        chosen = {"9": [SETTING_9], "16": [SETTING_16], "both": [SETTING_9, SETTING_16]}
        settings, seeds, test_boards = chosen[args.sizes], args.seeds, args.test_boards
    out = args.out / (datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_difficulty")
    out.mkdir(parents=True)
    texts = []
    for setting in settings:
        results = run_setting(setting, seeds, args.workers, test_boards)
        write_csv(setting, results, out)
        plot(setting, results, out)
        texts.append(report(setting, results, test_boards))
    text = "\n\n".join(texts)
    (out / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
