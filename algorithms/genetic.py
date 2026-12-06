"""A small genetic algorithm for finding varied grid routes."""

from __future__ import annotations

from dataclasses import replace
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


def _choose_parent(population: list[RoutePlan], rng: Random) -> RoutePlan:
    contestants = rng.sample(population, min(3, len(population)))
    return min(contestants, key=_fitness)


def _cross_routes(
    first: tuple[Cell, ...],
    second: tuple[Cell, ...],
    rng: Random,
) -> tuple[Cell, ...]:
    shared_cells = set(first[1:-1]) & set(second[1:-1])
    if not shared_cells:
        return rng.choice((first, second))

    crossing = rng.choice(tuple(shared_cells))
    first_index = first.index(crossing)
    second_index = second.index(crossing)
    child = first[:first_index] + second[second_index:]
    if len(set(child)) != len(child):
        return rng.choice((first, second))
    return child


def genetic_search(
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
    population_size: int = 20,
    generations: int = 25,
    seed: int = 0,
) -> RoutePlan:
    """Improve a population of feasible routes using crossover and mutation."""
    if population_size < 2:
        raise ValueError("The genetic algorithm needs a population of at least two.")
    if generations < 0:
        raise ValueError("The generation count cannot be negative.")

    rng = Random(seed)
    population: list[RoutePlan] = []
    battery_error: NoSafeRouteError | None = None
    evaluations = 0
    for _ in range(population_size * 5):
        path = randomized_breadth_first_search(
            city, start, goal, blocked_cells, rng, weather, wind_speed_kmh,
            wind_direction, package_weight_kg,
        )
        if rng.random() < 0.3:
            path = add_small_detour(city, path, blocked_cells, rng)
        evaluations += 1
        try:
            route = evaluate_route(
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
        population.append(route)
        if len(population) == population_size:
            break

    if not population:
        if battery_error is not None:
            raise battery_error
        raise NoSafeRouteError("The genetic algorithm could not build a safe route.")

    best_route = min(population, key=_fitness)
    for _ in range(generations):
        population.sort(key=_fitness)
        next_generation = population[:max(1, population_size // 4)]
        attempts = 0

        while len(next_generation) < population_size and attempts < population_size * 10:
            attempts += 1
            first = _choose_parent(population, rng)
            second = _choose_parent(population, rng)
            child_path = _cross_routes(first.path, second.path, rng)
            if rng.random() < 0.8:
                child_path = mutate_route(
                    city, child_path, blocked_cells, rng, weather,
                    wind_speed_kmh, wind_direction, package_weight_kg,
                )
            if rng.random() < 0.2:
                child_path = add_small_detour(city, child_path, blocked_cells, rng)
            evaluations += 1
            try:
                child = evaluate_route(
                    city, child_path, start, goal,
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
            next_generation.append(child)

        while len(next_generation) < population_size:
            next_generation.append(min(population, key=_fitness))
        population = next_generation
        generation_best = min(population, key=_fitness)
        if _fitness(generation_best) < _fitness(best_route):
            best_route = generation_best

    # Search effort: how many candidate routes were scored.
    return replace(best_route, expanded_nodes=evaluations)
