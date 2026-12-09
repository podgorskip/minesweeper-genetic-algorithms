"""
Visual demo: evolves a board with the direct GA, then shows the logic solver
stepping through it, one deduction step per frame.

Run: uv run examples/minesweeper/demo.py [--seed 0] [--budget 600] [--rows 9]
     [--cols 9] [--mines 10] [--save demo.gif] [--no-show]
Without --save the steps are shown in a window; any key or click advances.
"""

import argparse
import random
from collections.abc import Iterator
from dataclasses import dataclass

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from minesweeper.ea.direct_ga import direct_ga
from minesweeper.model.basic_types import Cell
from minesweeper.model.board import Board
from minesweeper.model.game import Game
from minesweeper.solver.rules import basic_rule, constraint_rule, subset_rule

NUMBER_COLORS = [
    "none",
    "tab:blue",
    "tab:green",
    "tab:red",
    "navy",
    "maroon",
    "teal",
    "black",
    "gray",
]


@dataclass
class Frame:
    """
    The solver state after one step.

    :param revealed: The cells opened so far.
    :type revealed: frozenset[Cell]
    :param flagged: The cells proven to be mines so far.
    :type flagged: frozenset[Cell]
    :param new_safe: The cells opened by this step.
    :type new_safe: frozenset[Cell]
    :param new_mines: The cells flagged by this step.
    :type new_mines: frozenset[Cell]
    :param title: A caption describing the step.
    :type title: str
    """

    revealed: frozenset[Cell]
    flagged: frozenset[Cell]
    new_safe: frozenset[Cell]
    new_mines: frozenset[Cell]
    title: str


def solver_frames(board: Board) -> Iterator[Frame]:
    """
    Replay ``solve()`` one deduction step at a time, using the same rule order.
    """
    game = Game(board)
    game.reveal(board.start)
    yield Frame(
        frozenset(game.revealed),
        frozenset(),
        frozenset(game.revealed),
        frozenset(),
        f"Click start {board.start}",
    )
    step = 0
    while not game.won:
        rule = "basic"
        safe, mines = basic_rule(game)
        if not safe and not mines:
            rule = "subset"
            safe, mines = subset_rule(game)
        if not safe and not mines:
            rule = "constraint"
            safe, mines = constraint_rule(game)
        if not safe and not mines:
            break
        step += 1
        before = set(game.revealed)
        game.flagged |= mines
        for cell in safe:
            game.reveal(cell)
        yield Frame(
            frozenset(game.revealed),
            frozenset(game.flagged),
            frozenset(game.revealed - before),
            frozenset(mines),
            f"Step {step}: {rule} rule ({len(safe)} safe, {len(mines)} mines)",
        )


def draw(ax: Axes, board: Board, frame: Frame, final: bool, solved: bool) -> None:
    ax.clear()
    ax.set_xlim(0, board.cols)
    ax.set_ylim(board.rows, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for r, c in board.cells():
        cell = (r, c)
        if cell in frame.revealed:
            face = "gold" if cell in frame.new_safe else "white"
        elif cell in frame.flagged:
            face = "salmon" if cell in frame.new_mines else "lightcoral"
        else:
            face = "lightgray"
        if final and cell in board.mines and cell not in frame.flagged:
            face = "plum"
        ax.add_patch(Rectangle((c, r), 1, 1, facecolor=face, edgecolor="gray"))
        if cell in frame.revealed and board.count(cell):
            n = board.count(cell)
            ax.text(
                c + 0.5,
                r + 0.5,
                str(n),
                ha="center",
                va="center",
                color=NUMBER_COLORS[n],
                fontweight="bold",
            )
        elif cell in frame.flagged:
            ax.text(c + 0.5, r + 0.5, "F", ha="center", va="center", fontweight="bold")
        elif final and cell in board.mines:
            ax.text(c + 0.5, r + 0.5, "*", ha="center", va="center", fontsize=14)
    title = frame.title
    if final:
        left = board.n_safe - len(frame.revealed)
        title += (
            "\nSOLVED"
            if solved
            else f"\nSTUCK: {left} safe cells left (purple = unfound mines)"
        )
    ax.set_title(title)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget", type=int, default=600)
    parser.add_argument("--rows", type=int, default=9)
    parser.add_argument("--cols", type=int, default=9)
    parser.add_argument("--mines", type=int, default=10)
    parser.add_argument("--save", help="write an animated GIF instead of showing")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    result = direct_ga(args.rows, args.cols, args.mines, args.budget, rng)
    board = result.best_board
    print(
        f"GA best fitness {result.best_fitness:.3f} after {result.evaluations} solves"
    )
    print(board)

    frames = list(solver_frames(board))
    solved = len(frames[-1].revealed) == board.n_safe

    if args.save or args.no_show:
        matplotlib.use("Agg")
    fig, ax = plt.subplots(figsize=(6, 6.5))

    def render(i: int) -> None:
        draw(ax, board, frames[i], i == len(frames) - 1, solved)

    if args.save:
        from matplotlib.animation import FuncAnimation, PillowWriter

        anim = FuncAnimation(fig, render, frames=len(frames), interval=1000)
        anim.save(args.save, writer=PillowWriter(fps=1))
        print(f"saved {args.save}")
        return
    if args.no_show:
        render(len(frames) - 1)
        return

    index = 0
    render(0)

    def advance(_event: object) -> None:
        nonlocal index
        if index < len(frames) - 1:
            index += 1
            render(index)
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect("key_press_event", advance)
    fig.canvas.mpl_connect("button_press_event", advance)
    plt.show()


if __name__ == "__main__":
    main()
