#!/bin/sh
# Runs the full verification: tests, type check, lint, then the behaviour checks.
set -e
cd "$(dirname "$0")/.."
uv run pytest -q
uv run mypy
uv run ruff check .
uv run verification/check_direct_ga.py
uv run verification/check_neat.py
uv run verification/show_best_board.py ga
