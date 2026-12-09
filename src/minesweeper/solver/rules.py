from collections.abc import Iterator

from minesweeper.model.basic_types import Cell
from minesweeper.model.game import Game

type Constraint = tuple[frozenset[Cell], int]
"""Hidden neighbours of a revealed number and the number of mines still missing there."""

type Deduction = tuple[set[Cell], set[Cell]]
"""Cells deduced to be safe and cells deduced to be mines."""


def constraints(game: Game) -> list[Constraint]:
    """
    For each revealed number touching hidden cells, collect its hidden neighbours
    and the number of mines that are still missing among them.
    """
    result: list[Constraint] = []
    for cell in game.revealed:
        neighbors = list(game.board.neighbors(cell))
        hidden = frozenset(
            n for n in neighbors if n not in game.revealed and n not in game.flagged
        )
        if hidden:
            missing = game.board.count(cell) - sum(n in game.flagged for n in neighbors)
            result.append((hidden, missing))
    return result


def basic_rule(game: Game) -> Deduction:
    """
    If a number has no mines missing, all its hidden neighbours are safe;
    if it misses as many mines as it has hidden neighbours, all of them are mines.
    """
    safe: set[Cell] = set()
    mines: set[Cell] = set()
    for hidden, missing in constraints(game):
        if missing == 0:
            safe |= hidden
        elif missing == len(hidden):
            mines |= hidden
    return safe, mines


def subset_rule(game: Game) -> Deduction:
    """
    If the hidden cells of constraint A are a subset of those of constraint B,
    then the difference B - A holds exactly ``missing(B) - missing(A)`` mines.
    """
    unique = list(set(constraints(game)))
    safe: set[Cell] = set()
    mines: set[Cell] = set()
    for a, missing_a in unique:
        for b, missing_b in unique:
            if a < b:
                difference, missing = b - a, missing_b - missing_a
                if missing == 0:
                    safe |= difference
                elif missing == len(difference):
                    mines |= difference
    return safe, mines


MAX_COMPONENT_SIZE = 30
"""Largest group of linked frontier cells the constraint rule will enumerate."""


def constraint_rule(game: Game) -> Deduction:
    """
    Treat the numbers as a constraint satisfaction problem: split the frontier into
    groups of linked cells and enumerate every mine placement consistent with the
    numbers. A cell that is a mine in all placements is a mine, and a cell that is
    a mine in none is safe. A cell that differs between placements is undecided,
    so it cannot be opened without guessing. The total mine count is ignored,
    so the rule only deduces what is certain.
    """
    safe: set[Cell] = set()
    mines: set[Cell] = set()
    for component in _components(constraints(game)):
        cells = sorted(set().union(*(hidden for hidden, _ in component)))
        if len(cells) > MAX_COMPONENT_SIZE:
            continue
        always_mine = set(cells)
        ever_mine: set[Cell] = set()
        for solution in _solutions(cells, component):
            always_mine &= solution
            ever_mine |= solution
        mines |= always_mine
        safe |= set(cells) - ever_mine
    return safe, mines


def _components(all_constraints: list[Constraint]) -> list[list[Constraint]]:
    """
    Group constraints that share hidden cells; they must be solved together.
    """
    unique = list(set(all_constraints))
    groups: list[tuple[set[Cell], list[Constraint]]] = []
    for constraint in unique:
        cells = set(constraint[0])
        members = [constraint]
        for group_cells, group_members in groups[:]:
            if group_cells & cells:
                cells |= group_cells
                members += group_members
                groups.remove((group_cells, group_members))
        groups.append((cells, members))
    return [members for _, members in groups]


def _solutions(
    cells: list[Cell], component: list[Constraint]
) -> Iterator[frozenset[Cell]]:
    """
    Backtrack over the cells, pruning as soon as a constraint is over- or
    under-filled, and yield each consistent set of mines.
    """
    by_cell: dict[Cell, list[int]] = {cell: [] for cell in cells}
    for index, (hidden, _) in enumerate(component):
        for cell in hidden:
            by_cell[cell].append(index)
    need = [missing for _, missing in component]
    left = [len(hidden) for hidden, _ in component]
    chosen: list[Cell] = []

    def place(position: int) -> Iterator[frozenset[Cell]]:
        if position == len(cells):
            yield frozenset(chosen)
            return
        cell = cells[position]
        for is_mine in (False, True):
            touched = by_cell[cell]
            for i in touched:
                left[i] -= 1
                need[i] -= is_mine
            if all(0 <= need[i] <= left[i] for i in touched):
                if is_mine:
                    chosen.append(cell)
                yield from place(position + 1)
                if is_mine:
                    chosen.pop()
            for i in touched:
                left[i] += 1
                need[i] += is_mine

    yield from place(0)
