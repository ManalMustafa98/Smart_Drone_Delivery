"""A straightforward simulated-annealing grid route planner."""

from __future__ import annotations

from dataclasses import replace
from math import exp
from random import Random

from environment.grid import Cell, CityGrid

from .routes import (
    NoSafeRouteError,
    RoutePlan,
    add_small_detour,
    evaluate_route,
    mutate_route,
    randomized_breadth_first_search,
)


def _fitness(route: RoutePlan) -> tuple[float, float]:
    return route.route_cost, route.distance_meters


def simulated_annealing_search(
    city: CityGrid,
    start: Cell,
    goal: Cell,
    *,
    weather: str = "Clear",
    wind_speed_kmh: int = 0,
    wind_direction: str = "North",
    package_weight_kg: float = 2.0,
    battery_budget_percent: float = float("inf"),
    blocked_cells: set[Cell] | frozenset[Cell] = frozenset(),
    iterations: int = 250,
    seed: int = 0,
) -> RoutePlan:
    """Search nearby routes, sometimes accepting a more costly route early on."""
    if iterations < 0:
        raise ValueError("The iteration count cannot be negative.")

    rng = Random(seed)
    current: RoutePlan | None = None
    battery_error: NoSafeRouteError | None = None
    evaluations = 0
    for _ in range(25):
        path = randomized_breadth_first_search(
            city, start, goal, blocked_cells, rng, weather, wind_speed_kmh,
            wind_direction, package_weight_kg,
        )
        if rng.random() < 0.3:
            path = add_small_detour(city, path, blocked_cells, rng)
        evaluations += 1
        try:
            current = evaluate_route(
                city, path, start, goal,
                weather=weather,
                wind_speed_kmh=wind_speed_kmh,
                wind_direction=wind_direction,
                package_weight_kg=package_weight_kg,
                battery_budget_percent=battery_budget_percent,
                blocked_cells=blocked_cells,
            )
        except NoSafeRouteError as error:
            if "battery" in str(error).lower():
                battery_error = error
            continue
        break

    if current is None:
        if battery_error is not None:
            raise battery_error
        raise NoSafeRouteError("Simulated annealing could not build a safe route.")

    best = current
    for iteration in range(iterations):
        if rng.random() < 0.75:
            candidate_path = mutate_route(
                city, current.path, blocked_cells, rng, weather,
                wind_speed_kmh, wind_direction, package_weight_kg,
            )
        else:
            candidate_path = add_small_detour(
                city, current.path, blocked_cells, rng
            )
        if candidate_path == current.path:
            continue

        evaluations += 1
        try:
            candidate = evaluate_route(
                city, candidate_path, start, goal,
                weather=weather,
                wind_speed_kmh=wind_speed_kmh,
                wind_direction=wind_direction,
                package_weight_kg=package_weight_kg,
                battery_budget_percent=battery_budget_percent,
                blocked_cells=blocked_cells,
            )
        except NoSafeRouteError:
            continue

        temperature = 2.0 * (1.0 - iteration / max(1, iterations)) + 0.05
        cost_change = candidate.route_cost - current.route_cost
        if cost_change < 0 or rng.random() < exp(-cost_change / temperature):
            current = candidate
        if _fitness(candidate) < _fitness(best):
            best = candidate

    # Search effort: how many candidate routes were scored.
    return replace(best, expanded_nodes=evaluations)
