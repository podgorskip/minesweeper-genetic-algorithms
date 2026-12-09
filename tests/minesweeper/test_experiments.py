import math

import pytest

from minesweeper.experiments import METHODS, Setting, paired_test, run_seed


def test_paired_test_counts_and_direction() -> None:
    a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    b = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0]
    t = paired_test(a, b)
    assert (t.wins, t.losses, t.ties) == (5, 0, 1)
    assert t.mean_diff == pytest.approx(5 / 6)
    assert t.sign_p == pytest.approx(2 * 0.5**5)
    assert t.wilcoxon_p < 0.1


def test_paired_test_with_no_difference() -> None:
    t = paired_test([1.0, 2.0], [1.0, 2.0])
    assert t.ties == 2
    assert t.sign_p == 1.0
    assert math.isnan(t.wilcoxon_p)


def test_paired_test_rejects_unpaired_samples() -> None:
    with pytest.raises(ValueError):
        paired_test([1.0], [1.0, 2.0])


def test_run_seed_gives_every_method_the_same_budget() -> None:
    setting = Setting(9, 9, 10, budget=40, test_boards=5)
    runs = run_seed(setting, 0)
    assert set(runs) == set(METHODS)
    for run in runs.values():
        assert len(run.curve) == 40
        assert 0.0 <= run.best_fitness <= 1.0
        assert 1 <= run.evals_to_solvable <= 41
    assert runs["ga"].solvable_rate is None
    assert runs["neat"].solvable_rate is not None


def test_run_seed_is_reproducible() -> None:
    setting = Setting(9, 9, 10, budget=30, test_boards=5)
    a, b = run_seed(setting, 3), run_seed(setting, 3)
    for m in METHODS:
        assert a[m].curve == b[m].curve
        assert a[m].solvable_rate == b[m].solvable_rate
