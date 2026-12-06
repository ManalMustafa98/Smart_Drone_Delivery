"""Shared, small helpers for the non-A* route planners."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from random import Random

from environment.constraints import MovementCost, movement_cost
from environment.grid import Cell, CityGrid


class NoSafeRouteError(ValueError):
    """Raised when no route satisfies the map and battery constraints."""


@dataclass(frozen=True)
class RoutePlan:
    path: tuple[Cell, ...]
    route_cost: float
    distance_meters: float
    duration_seconds: float
    energy_percent: float
    expanded_nodes: int = 0
    explored: tuple[Cell, ...] = ()
    # Step-by-step A* search record (algorithms.astart.AStarTrace); None for GA/SA.
    trace: object | None = None


def _validate_request(
    city: CityGrid,
    start: Cell,
    goal: Cell,
    blocked_cells: set[Cell] | frozenset[Cell],
    weather: str,
    wind_speed_kmh: int,
    wind_direction: str,
    package_weight_kg: float,
) -> None:
    for label, cell in (("Start", start), ("Destination", goal)):
        error = city.location_error(cell)
        if error:
            raise NoSafeRouteError(f"{label}: {error}")
    try:
        movement_cost(
            (0, 0), (1, 0), weather, wind_speed_kmh,
            wind_direction, package_weight_kg,
        )
    except ValueError as error:
        raise NoSafeRouteError(str(error)) from error
    if start != goal and goal in blocked_cells:
        raise NoSafeRouteError(
            "The destination is temporarily within an obstacle's safety zone."
        )


def randomized_breadth_first_search(
    city: CityGrid,
    start: Cell,
    goal: Cell,
    blocked_cells: set[Cell] | frozenset[Cell],
    rng: Random,
    weather: str,
    wind_speed_kmh: int,
    wind_direction: str,
    package_weight_kg: float,
) -> tuple[Cell, ...]:
    """Find a shortest-step route, randomizing equal-length choices."""
    _validate_request(
        city, start, goal, blocked_cells, weather, wind_speed_kmh,
        wind_direction, package_weight_kg,
    )
    if start == goal:
        return (start,)

    queue = deque([start])
    parent: dict[Cell, Cell] = {}
    visited = {start}
    offsets = ((1, 0), (-1, 0), (0, 1), (0, -1))

    while queue:
        current = queue.popleft()
        neighbors = [
            (current[0] + dx, current[1] + dy)
            for dx, dy in offsets
        ]
        rng.shuffle(neighbors)
        for neighbor in neighbors:
            if neighbor in visited or not city.is_walkable(neighbor):
                continue
            if neighbor in blocked_cells and neighbor != start:
                continue
            visited.add(neighbor)
            parent[neighbor] = current
            if neighbor == goal:
                path = [goal]
                while path[-1] != start:
                    path.append(parent[path[-1]])
                path.reverse()
                return tuple(path)
            queue.append(neighbor)

    raise NoSafeRouteError(
        "No safe route is available around buildings, no-fly zones, and obstacles."
    )


def evaluate_route(
    city: CityGrid,
    path: tuple[Cell, ...],
    start: Cell,
    goal: Cell,
    *,
    weather: str,
    wind_speed_kmh: int,
    wind_direction: str,
    package_weight_kg: float,
    battery_budget_percent: float,
    blocked_cells: set[Cell] | frozenset[Cell],
) -> RoutePlan:
    """Calculate shared route metrics and reject unsafe candidate paths."""
    _validate_request(
        city, start, goal, blocked_cells, weather, wind_speed_kmh,
        wind_direction, package_weight_kg,
    )
    if not path or path[0] != start or path[-1] != goal:
        raise NoSafeRouteError("The candidate route does not reach its destination.")
    if len(set(path)) != len(path):
        raise NoSafeRouteError("The candidate route loops through a cell more than once.")
    if any(
        not city.is_walkable(cell)
        or (cell in blocked_cells and cell != start)
        for cell in path
    ):
        raise NoSafeRouteError("The candidate route crosses a blocked cell.")

    total_cost = 0.0
    total_distance = 0.0
    total_duration = 0.0
    total_energy = 0.0
    try:
        for first, second in zip(path, path[1:]):
            step: MovementCost = movement_cost(
                first, second, weather, wind_speed_kmh,
                wind_direction, package_weight_kg,
            )
            total_cost += step.route_cost
            total_distance += step.distance_meters
            total_duration += step.duration_seconds
            total_energy += step.energy_percent
    except ValueError as error:
        raise NoSafeRouteError(str(error)) from error

    if total_energy > battery_budget_percent + 1e-9:
        raise NoSafeRouteError(
            "No safe route fits the available battery while retaining the safety reserve."
        )
    return RoutePlan(
        path, total_cost, total_distance, total_duration, total_energy
    )


def mutate_route(
    city: CityGrid,
    path: tuple[Cell, ...],
    blocked_cells: set[Cell] | frozenset[Cell],
    rng: Random,
    weather: str,
    wind_speed_kmh: int,
    wind_direction: str,
    package_weight_kg: float,
) -> tuple[Cell, ...]:
    """Replace one route section with a different randomized shortest section."""
    if len(path) < 3:
        return add_small_detour(city, path, blocked_cells, rng)

    start_index = rng.randrange(0, len(path) - 2)
    end_index = rng.randrange(start_index + 2, len(path))
    section_start = path[start_index]
    section_end = path[end_index]
    section_blocks = set(blocked_cells)
    section_blocks.update(path[:start_index])
    section_blocks.update(path[end_index + 1:])
    section_blocks.discard(section_start)
    section_blocks.discard(section_end)

    try:
        replacement = randomized_breadth_first_search(
            city, section_start, section_end, section_blocks, rng,
            weather, wind_speed_kmh, wind_direction, package_weight_kg,
        )
    except NoSafeRouteError:
        return path

    changed_path = path[:start_index] + replacement + path[end_index + 1:]
    if len(set(changed_path)) != len(changed_path) or changed_path == path:
        return add_small_detour(city, path, blocked_cells, rng)
    return changed_path


def add_small_detour(
    city: CityGrid,
    path: tuple[Cell, ...],
    blocked_cells: set[Cell] | frozenset[Cell],
    rng: Random,
) -> tuple[Cell, ...]:
    """Add a safe two-cell loop around one route edge to create a variant."""
    options: list[tuple[int, Cell, Cell]] = []
    for index, (first, second) in enumerate(zip(path, path[1:])):
        delta_col = second[0] - first[0]
        sides = ((0, 1), (0, -1)) if delta_col else ((1, 0), (-1, 0))
        for side_col, side_row in sides:
            first_detour = (first[0] + side_col, first[1] + side_row)
            second_detour = (second[0] + side_col, second[1] + side_row)
            if (
                first_detour not in path
                and second_detour not in path
                and first_detour not in blocked_cells
                and second_detour not in blocked_cells
                and city.is_walkable(first_detour)
                and city.is_walkable(second_detour)
            ):
                options.append((index, first_detour, second_detour))

    if not options:
        return path
    index, first_detour, second_detour = rng.choice(options)
    return (
        path[:index + 1]
        + (first_detour, second_detour)
        + path[index + 1:]
    )
