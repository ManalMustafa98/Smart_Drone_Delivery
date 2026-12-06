"""A straightforward A* search for safe grid routes.

Every search also records a step-by-step trace (``AStarTrace``) so the
dashboard can replay *why* each cell was chosen: at every step A* expands the
cell with the lowest f = g + h in the open list, breaking ties by the smaller
(column, row), exactly as the priority queue below does.
"""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from math import inf

from environment.constraints import minimum_step_cost, movement_cost
from environment.grid import Cell, CityGrid
from .routes import NoSafeRouteError, RoutePlan

AStarRoute = RoutePlan


@dataclass(frozen=True)
class NodeRecord:
    """The values A* holds for one cell at one moment of the search."""

    cell: Cell
    g: float
    h: float
    f: float
    parent: Cell | None


@dataclass(frozen=True)
class SearchStep:
    """One decision: the cell taken from the open list, and the neighbour
    records it added or improved (``improved`` marks cells already seen)."""

    node: NodeRecord
    updates: tuple[NodeRecord, ...]
    improved: tuple[bool, ...]
    is_goal: bool = False


@dataclass(frozen=True)
class AStarTrace:
    start: Cell
    goal: Cell
    start_node: NodeRecord
    steps: tuple[SearchStep, ...]
    step_lower_bound: float


def astar_search(
    city: CityGrid,
    start: Cell,
    goal: Cell,
    *,
    weather: str = "Clear",
    wind_speed_kmh: int = 0,
    wind_direction: str = "North",
    package_weight_kg: float = 2.0,
    battery_budget_percent: float = inf,
    blocked_cells: set[Cell] | frozenset[Cell] = frozenset(),
) -> AStarRoute:
    """Find the lowest-cost cardinal route that fits the battery budget."""
    for label, cell in (("Start", start), ("Destination", goal)):
        error = city.location_error(cell)
        if error:
            raise NoSafeRouteError(f"{label}: {error}")

    if start == goal:
        return AStarRoute((start,), 0.0, 0.0, 0.0, 0.0, 0)
    if goal in blocked_cells:
        raise NoSafeRouteError(
            "The destination is temporarily within an obstacle's safety zone."
        )

    try:
        step_lower_bound = minimum_step_cost(
            weather, wind_speed_kmh, package_weight_kg
        )
    except ValueError as error:
        raise NoSafeRouteError(str(error)) from error

    def heuristic(cell: Cell) -> float:
        # Manhattan distance scaled by the cheapest possible step, so h never
        # overestimates the remaining cost (admissible).
        return (abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])) * step_lower_bound

    g = 0.0
    h = heuristic(start)
    f = g + h
    open_list: list[tuple[float, Cell]] = [(f, start)]
    parent: dict[Cell, Cell] = {}
    g_score: dict[Cell, float] = {start: g}
    h_score: dict[Cell, float] = {start: h}
    energy_used: dict[Cell, float] = {start: 0.0}
    distance: dict[Cell, float] = {start: 0.0}
    travel_time: dict[Cell, float] = {start: 0.0}
    closed_set: set[Cell] = set()
    explored_order: list[Cell] = []
    steps: list[SearchStep] = []
    expanded_nodes = 0
    battery_limited = False

    def record(cell: Cell) -> NodeRecord:
        return NodeRecord(
            cell, g_score[cell], h_score[cell],
            g_score[cell] + h_score[cell], parent.get(cell),
        )

    while open_list:
        _, current = heappop(open_list)
        if current in closed_set:
            continue

        if current == goal:
            steps.append(SearchStep(record(goal), (), (), is_goal=True))
            path = [current]
            while current in parent:
                current = parent[current]
                path.append(current)
            path.reverse()
            trace = AStarTrace(
                start, goal, NodeRecord(start, 0.0, heuristic(start), heuristic(start), None),
                tuple(steps), step_lower_bound,
            )
            return AStarRoute(
                tuple(path),
                g_score[goal],
                distance[goal],
                travel_time[goal],
                energy_used[goal],
                expanded_nodes,
                tuple(explored_order),
                trace,
            )

        current_record = record(current)
        closed_set.add(current)
        explored_order.append(current)
        expanded_nodes += 1
        updates: list[NodeRecord] = []
        improved: list[bool] = []
        col, row = current
        neighbors = (
            (col + 1, row),
            (col - 1, row),
            (col, row + 1),
            (col, row - 1),
        )

        for neighbor in neighbors:
            if neighbor in closed_set or not city.is_walkable(neighbor):
                continue
            if neighbor in blocked_cells and neighbor != start:
                continue

            try:
                step = movement_cost(
                    current,
                    neighbor,
                    weather,
                    wind_speed_kmh,
                    wind_direction,
                    package_weight_kg,
                )
            except ValueError as error:
                raise NoSafeRouteError(str(error)) from error

            next_energy = energy_used[current] + step.energy_percent
            if next_energy > battery_budget_percent + 1e-9:
                battery_limited = True
                continue

            g = g_score[current] + step.route_cost
            if g >= g_score.get(neighbor, inf):
                continue

            already_seen = neighbor in g_score
            parent[neighbor] = current
            g_score[neighbor] = g
            h_score[neighbor] = heuristic(neighbor)
            energy_used[neighbor] = next_energy
            distance[neighbor] = distance[current] + step.distance_meters
            travel_time[neighbor] = travel_time[current] + step.duration_seconds

            f = g + h_score[neighbor]
            heappush(open_list, (f, neighbor))
            updates.append(record(neighbor))
            improved.append(already_seen)

        steps.append(SearchStep(current_record, tuple(updates), tuple(improved)))

    if battery_limited:
        reason = "No safe route fits the available battery while retaining the safety reserve."
    else:
        reason = "No safe route is available around buildings, no-fly zones, and obstacles."
    raise NoSafeRouteError(reason)


@dataclass
class ReplayState:
    """What the search looked like at one step of the replay."""

    step: SearchStep
    closed: dict[Cell, NodeRecord]
    open: dict[Cell, NodeRecord]
    candidates: list[NodeRecord]


def replay_state(trace: AStarTrace, index: int) -> ReplayState:
    """Rebuild the open and closed lists just before step ``index`` is taken.

    ``candidates`` is the open list sorted the way the priority queue orders
    it (lowest f, then smallest cell), so ``candidates[0]`` is the cell A*
    expands at this step.
    """
    index = max(0, min(index, len(trace.steps) - 1))
    discovered: dict[Cell, NodeRecord] = {trace.start: trace.start_node}
    closed: dict[Cell, NodeRecord] = {}
    for past in trace.steps[:index]:
        closed[past.node.cell] = past.node
        for update in past.updates:
            discovered[update.cell] = update
    open_nodes = {cell: node for cell, node in discovered.items() if cell not in closed}
    candidates = sorted(open_nodes.values(), key=lambda node: (node.f, node.cell))
    return ReplayState(trace.steps[index], closed, open_nodes, candidates)
