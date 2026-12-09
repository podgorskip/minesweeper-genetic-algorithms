"""
Runs uniform sampling, the direct GA and NEAT with the same ``solve()`` budget on
paired seeds, then prints paired tests and saves a CSV and plots.

Run: uv run examples/minesweeper/run_experiments.py [--seeds 30] [--workers 4]
     [--quick] [--out results]
Each run is saved in its own folder: <out>/<YYYY-MM-DD_HH-MM-SS>/.
"""

import argparse
import csv
import statistics
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from minesweeper.experiments import (
    METHODS,
    PairedTest,
    Run,
    Setting,
    paired_test,
    run_seed,
)

SETTINGS = [Setting(9, 9, 10, 600), Setting(16, 16, 40, 1500)]
COLORS = {"uniform": "tab:gray", "ga": "tab:blue", "neat": "tab:red"}
LABELS = {"uniform": "uniform sampling", "ga": "direct GA", "neat": "NEAT"}
METRICS = [
    ("best_fitness", "best fitness within budget", True),
    ("evals_to_solvable", "evaluations to first solvable board", False),
    ("solvable_rate", "solvable rate on new test boards", True),
]
PAIRS = [("neat", "uniform"), ("ga", "uniform"), ("ga", "neat")]


def _task(args: tuple[Setting, int]) -> dict[str, Run]:
    return run_seed(*args)


def run_setting(setting: Setting, seeds: int, workers: int) -> list[dict[str, Run]]:
    tasks = [(setting, seed) for seed in range(seeds)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(tqdm(pool.map(_task, tasks), total=seeds, desc=setting.name))


def values(runs: list[dict[str, Run]], method: str, metric: str) -> list[float] | None:
    got = [getattr(r[method], metric) for r in runs]
    return None if any(v is None for v in got) else [float(v) for v in got]


def write_csv(setting: Setting, runs: list[dict[str, Run]], out: Path) -> None:
    with open(out / f"{setting.name}_runs.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "seed",
                "method",
                "best_fitness",
                "evals_to_solvable",
                "solvable_rate",
                "search_time_s",
                "time_per_board_s",
            ]
        )
        for seed, run in enumerate(runs):
            for m in METHODS:
                r = run[m]
                writer.writerow(
                    [
                        seed,
                        m,
                        r.best_fitness,
                        r.evals_to_solvable,
                        r.solvable_rate,
                        f"{r.search_time:.3f}",
                        r.time_per_board,
                    ]
                )


def report(setting: Setting, runs: list[dict[str, Run]]) -> str:
    lines = [
        f"Setting: {setting.name}, budget {setting.budget}, {len(runs)} paired seeds, "
        + f"{setting.test_boards} test boards",
        "",
        "Means over seeds:",
    ]
    for metric, label, _ in METRICS:
        parts = []
        for m in METHODS:
            v = values(runs, m, metric)
            if v is not None:
                parts.append(f"{LABELS[m]} {statistics.mean(v):.3f}")
        lines.append(f"  {label}: " + ", ".join(parts))
    times = ", ".join(
        f"{LABELS[m]} {statistics.mean(r[m].search_time for r in runs):.1f}s"
        for m in METHODS
    )
    lines.append(f"  search time: {times}")
    for m in ("uniform", "neat"):
        v = [x for r in runs if (x := r[m].time_per_board) is not None]
        lines.append(
            f"  generation time per test board ({LABELS[m]}): "
            f"{statistics.mean(v) * 1000:.2f} ms"
        )
    lines += ["", "Paired tests (a vs b; two-sided p-values):"]
    for metric, label, larger_better in METRICS:
        lines.append(f"  {label} ({'higher' if larger_better else 'lower'} is better)")
        for a, b in PAIRS:
            va, vb = values(runs, a, metric), values(runs, b, metric)
            if va is None or vb is None:
                continue
            t: PairedTest = paired_test(va, vb)
            lines.append(
                f"    {LABELS[a]} vs {LABELS[b]}: a>b {t.wins}, a<b {t.losses}, "
                f"ties {t.ties}, mean diff {t.mean_diff:+.3f}, "
                f"sign p={t.sign_p:.4g}, wilcoxon p={t.wilcoxon_p:.4g}"
            )
    return "\n".join(lines)


def plot(setting: Setting, runs: list[dict[str, Run]], out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    xs = range(1, setting.budget + 1)
    for m in METHODS:
        curves = [r[m].curve for r in runs]
        mean = [statistics.mean(c[i] for c in curves) for i in range(setting.budget)]
        sd = [statistics.pstdev(c[i] for c in curves) for i in range(setting.budget)]
        ax1.plot(xs, mean, color=COLORS[m], label=LABELS[m])
        ax1.fill_between(
            xs,
            [max(0, a - b) for a, b in zip(mean, sd)],
            [min(1, a + b) for a, b in zip(mean, sd)],
            color=COLORS[m],
            alpha=0.15,
        )
    ax1.set(
        xlabel="solve() evaluations",
        ylabel="best fitness so far",
        title="Learning curves (mean ± sd over seeds)",
    )
    ax1.set_xscale("log")
    ax1.legend()
    data = [values(runs, m, "solvable_rate") for m in ("uniform", "neat")]
    ax2.boxplot(
        [d for d in data if d is not None], tick_labels=["uniform sampling", "NEAT"]
    )
    ax2.set(ylabel="solvable rate", title="Solvable rate on new test boards")
    fig.suptitle(
        f"{setting.rows}x{setting.cols}, {setting.mines} mines, budget {setting.budget}"
    )
    fig.tight_layout()
    fig.savefig(out / f"{setting.name}.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--quick", action="store_true", help="3 seeds, tiny budget")
    args = parser.parse_args()
    settings = [Setting(9, 9, 10, 20, test_boards=20)] if args.quick else SETTINGS
    seeds = 3 if args.quick else args.seeds
    out = args.out / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out.mkdir(parents=True)
    summary = []
    for setting in settings:
        runs = run_setting(setting, seeds, args.workers)
        write_csv(setting, runs, out)
        plot(setting, runs, out)
        summary.append(report(setting, runs))
    text = "\n\n".join(summary)
    (out / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
