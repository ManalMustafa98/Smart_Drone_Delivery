"""A small cell-based delivery simulation using the selected route planner."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

from algorithms.annealing import simulated_annealing_search
from algorithms.astart import NoSafeRouteError, astar_search
from algorithms.genetic import genetic_search
from algorithms.routes import RoutePlan
from environment.constraints import (
    BATTERY_RESERVE_PERCENT,
    MovementCost,
    movement_cost,
    validate_package_weight,
)
from environment.grid import Cell, CityGrid
from environment.obstacles import ObstacleField

SIMULATION_SECONDS_PER_REAL_SECOND = 30.0
MAX_SAFE_WAIT_SECONDS = 900.0
RETRY_INTERVAL_SECONDS = 5.0


@dataclass(frozen=True)
class MissionParameters:
    package_weight_kg: float = 2.0
    battery_capacity_percent: float = 100.0
    weather: str = "Clear"
    wind_speed_kmh: int = 0
    wind_direction: str = "North"
    birds_enabled: bool = False
    drones_enabled: bool = False
    algorithm: str = "A* Search"


@dataclass(frozen=True)
class MissionResult:
    distance_meters: float
    route_cost: float
    battery_consumed_percent: float
    planner_time_seconds: float
    delivery_time_minutes: float
    replanning_count: int
    collisions: int
    delivery_success: bool
    search_effort: int = 0


@dataclass(frozen=True)
class PlannerComparison:
    distance_meters: float | None
    route_cost: float | None
    battery_used_percent: float | None
    duration_seconds: float | None
    error: str | None = None
    planning_seconds: float | None = None
    search_effort: int | None = None
    replans: int | None = None
    measured: bool = False


class MissionSimulator:
    """Moves one drone along safe planned routes and reports mission data."""

    def __init__(self, city: CityGrid, obstacles: ObstacleField) -> None:
        self.city = city
        self.obstacles = obstacles
        self.reset()

    def reset(self) -> None:
        self.status = "idle"
        self.message = "Set pickup and drop-off locations to begin."
        self.start_cell: Cell = (0, 0)
        self.pickup: Cell | None = None
        self.dropoff: Cell | None = None
        self.params = MissionParameters()
        self.current_cell = self.start_cell
        self.traveled_cells: list[Cell] = [self.start_cell]
        self.path: tuple[Cell, ...] = ()
        self.path_index = 0
        self.edge_progress = 0.0
        self.edge_cost: MovementCost | None = None
        self._edge_elapsed = 0.0
        self.stage = "to pickup"
        self.carries_parcel = False
        self.elapsed_seconds = 0.0
        self.distance_meters = 0.0
        self.route_cost = 0.0
        self.battery_remaining = 100.0
        self.replanning_count = 0
        self.collisions = 0
        self.planner_time_seconds = 0.0
        self.search_effort = 0
        self.explored_cells: tuple[Cell, ...] = ()
        self.search_trace = None
        self.planner_comparisons: dict[str, PlannerComparison] = {}
        self._waiting_seconds = 0.0
        self._retry_seconds = 0.0
        self._last_edge_target: Cell | None = None
        self._last_weather_signature: tuple[object, ...] | None = None
        self._pending_params: MissionParameters | None = None
        self._paused_from_status = "running"

    @property
    def is_active(self) -> bool:
        return self.status in ("running", "paused", "waiting")

    @property
    def has_route(self) -> bool:
        return bool(self.path)

    @property
    def position(self) -> tuple[float, float]:
        if not self.path:
            return float(self.current_cell[0]), float(self.current_cell[1])
        if self.path_index + 1 >= len(self.path):
            cell = self.path[-1]
            return float(cell[0]), float(cell[1])
        start = self.path[self.path_index]
        end = self.path[self.path_index + 1]
        progress = self.edge_progress
        return (
            start[0] + (end[0] - start[0]) * progress,
            start[1] + (end[1] - start[1]) * progress,
        )

    @property
    def result(self) -> MissionResult:
        return MissionResult(
            distance_meters=self.distance_meters,
            route_cost=self.route_cost,
            battery_consumed_percent=max(
                0.0, self.params.battery_capacity_percent - self.battery_remaining
            ),
            planner_time_seconds=self.planner_time_seconds,
            delivery_time_minutes=self.elapsed_seconds / 60.0,
            replanning_count=self.replanning_count,
            collisions=self.collisions,
            delivery_success=self.status == "delivered",
            search_effort=self.search_effort,
        )

    def start(
        self,
        pickup: Cell | None,
        dropoff: Cell | None,
        params: MissionParameters,
    ) -> tuple[bool, str]:
        self.reset()
        self.params = params
        self.battery_remaining = params.battery_capacity_percent
        self.pickup = pickup
        self.dropoff = dropoff

        if pickup is None or dropoff is None:
            return False, "Choose pickup and drop-off locations before starting."
        for label, cell in (("Pickup", pickup), ("Drop-off", dropoff)):
            error = self.city.location_error(cell)
            if error:
                return False, f"{label}: {error}"
        if pickup == dropoff:
            return False, "Pickup and drop-off locations must be different."
        weight_error = validate_package_weight(params.package_weight_kg)
        if weight_error:
            return False, weight_error
        if params.weather == "Heavy Rain":
            return False, "Heavy rain prevents safe flight. Choose lighter weather."
        if not 0 < params.battery_capacity_percent <= 100:
            return False, "Battery capacity must be between 1% and 100%."
        if params.battery_capacity_percent <= BATTERY_RESERVE_PERCENT:
            return False, "Battery capacity must exceed the 15% safety reserve."
        planner_names = (
            "A* Search", "Genetic Algorithm", "Simulated Annealing",
        )
        if params.algorithm not in (*planner_names, "Compare All"):
            return False, f"Unknown route planner: {params.algorithm}."

        battery_budget = params.battery_capacity_percent - BATTERY_RESERVE_PERCENT
        selected_planner = (
            "A* Search" if params.algorithm == "Compare All" else params.algorithm
        )
        # Check, before take-off, that the selected planner can reach the
        # pickup and then the drop-off. Only the planner that will fly is run.
        for algorithm in (selected_planner,):
            planning_started = perf_counter()
            try:
                outbound = self._search(
                    self.start_cell, pickup, params, battery_budget, set(),
                    algorithm=algorithm, record_time=False,
                )
                inbound = self._search(
                    pickup, dropoff, params,
                    battery_budget - outbound.energy_percent, set(),
                    algorithm=algorithm, record_time=False,
                )
            except NoSafeRouteError as error:
                self.planner_comparisons[algorithm] = PlannerComparison(
                    None, None, None, None, str(error)
                )
            else:
                self.planner_comparisons[algorithm] = PlannerComparison(
                    outbound.distance_meters + inbound.distance_meters,
                    outbound.route_cost + inbound.route_cost,
                    outbound.energy_percent + inbound.energy_percent,
                    outbound.duration_seconds + inbound.duration_seconds,
                    planning_seconds=perf_counter() - planning_started,
                    search_effort=outbound.expanded_nodes + inbound.expanded_nodes,
                )

        selected_comparison = self.planner_comparisons[selected_planner]
        if selected_comparison.error is not None:
            return False, selected_comparison.error

        self.current_cell = self.start_cell
        self.stage = "to pickup"
        self._last_weather_signature = self._settings_signature(params)
        try:
            self.path = self._plan_current_leg(params)
        except NoSafeRouteError as error:
            if not (params.birds_enabled or params.drones_enabled):
                return False, str(error)
            self.status = "waiting"
            self.message = f"Waiting for a safe route: {error}"
            self._waiting_seconds = 0.0
            self._retry_seconds = 0.0
        else:
            self.status = "running"
            message_prefix = (
                "All planners compared; A* route ready."
                if params.algorithm == "Compare All"
                else f"{params.algorithm} route ready."
            )
            self.message = (
                f"{message_prefix} Estimated delivery: "
                f"{(selected_comparison.duration_seconds or 0.0) / 60:.1f} min."
            )
        return True, self.message

    def pause(self) -> bool:
        if self.status not in ("running", "waiting"):
            return False
        self._paused_from_status = self.status
        self.status = "paused"
        self.message = "Simulation paused."
        return True

    def resume(self) -> bool:
        if self.status != "paused":
            return False
        self.status = self._paused_from_status
        self.message = "Simulation resumed."
        return True

    def update(self, real_delta_seconds: float, live_params: MissionParameters) -> None:
        if self.status not in ("running", "waiting"):
            return
        delta = max(0.0, min(real_delta_seconds, 0.1))
        simulation_delta = delta * SIMULATION_SECONDS_PER_REAL_SECOND
        self._advance(simulation_delta, live_params)

    def _advance(self, delta_seconds: float, live_params: MissionParameters) -> None:
        if self.status not in ("running", "waiting"):
            return
        self.elapsed_seconds += delta_seconds

        current_signature = self._settings_signature(live_params)
        if current_signature != self._last_weather_signature:
            if self.edge_progress <= 1e-9:
                self.params = self._runtime_params(live_params)
                self._last_weather_signature = current_signature
                if self.params.weather == "Heavy Rain":
                    self._wait("Heavy rain is unsafe; waiting for conditions to clear.")
                else:
                    self._replan("Weather, wind, or dynamic obstacle settings changed")
                return
            self._pending_params = self._runtime_params(live_params)

        if self.status == "waiting":
            self._waiting_seconds += delta_seconds
            self._retry_seconds += delta_seconds
            if self._waiting_seconds >= MAX_SAFE_WAIT_SECONDS:
                self._abort("No safe route became available; the mission was aborted.")
                return
            if self._retry_seconds >= RETRY_INTERVAL_SECONDS:
                self._retry_seconds = 0.0
                if self.params.weather == "Heavy Rain":
                    self.message = "Waiting for heavy rain to clear."
                else:
                    self._replan("Retrying after temporary obstacle blockage")
            return

        if self.params.weather == "Heavy Rain":
            self._wait("Heavy rain is unsafe; waiting for conditions to clear.")
            return
        if len(self.path) <= 1 or self.path_index + 1 >= len(self.path):
            self._finish_leg()
            return

        target = self.path[self.path_index + 1]
        if self.edge_cost is None:
            self.edge_cost = self._cost_for_current_edge(target)
            self._last_edge_target = target
            if self._edge_is_unsafe(target, self.edge_cost.duration_seconds):
                self.edge_cost = None
                # Replan; the drone only waits if no route is safe right now.
                self._replan("A moving obstacle entered the route's safety buffer")
                return

        remaining = self.edge_cost.duration_seconds - self._edge_elapsed
        moved_seconds = min(delta_seconds, remaining)
        # Only count the time flown: the rest of a frame that ends on a cell is
        # not used for movement, so it must not lengthen the flight time.
        self.elapsed_seconds -= delta_seconds - moved_seconds
        fraction = moved_seconds / self.edge_cost.duration_seconds
        self._edge_elapsed += moved_seconds
        self.edge_progress = min(
            1.0, self._edge_elapsed / self.edge_cost.duration_seconds
        )
        self.distance_meters += self.edge_cost.distance_meters * fraction
        self.route_cost += self.edge_cost.route_cost * fraction
        energy_used = self.edge_cost.energy_percent * fraction
        self.battery_remaining = max(0.0, self.battery_remaining - energy_used)
        if self._edge_elapsed + 1e-9 >= self.edge_cost.duration_seconds:
            self.current_cell = target
            self.traveled_cells.append(target)
            self.path_index += 1
            self.edge_progress = 0.0
            self.edge_cost = None
            self._edge_elapsed = 0.0
            if self._last_edge_target != target:
                raise RuntimeError("Completed edge did not match its planned target.")
            if self.path_index + 1 >= len(self.path):
                self._finish_leg()
            if self._pending_params is not None and self.status == "running":
                self.params = self._pending_params
                self._pending_params = None
                self._last_weather_signature = self._settings_signature(self.params)
                if self.params.weather == "Heavy Rain":
                    self._wait("Heavy rain is unsafe; waiting for conditions to clear.")
                else:
                    self._replan("Weather, wind, or dynamic obstacle settings changed")

    def _finish_leg(self) -> None:
        if self.stage == "to pickup":
            self.current_cell = self.pickup or self.current_cell
            self.carries_parcel = True
            self.stage = "to drop-off"
            try:
                self.path = self._plan_current_leg(self.params)
            except NoSafeRouteError as error:
                self._wait(f"Parcel collected; waiting for a safe delivery route: {error}")
                return
            self.path_index = 0
            self.message = "Parcel collected. Flying to the drop-off location."
            return
        self.current_cell = self.dropoff or self.current_cell
        self.carries_parcel = False
        self.status = "delivered"
        self.message = "Package delivered successfully; parcel released."

    def _plan_current_leg(self, params: MissionParameters) -> tuple[Cell, ...]:
        target = self.pickup if self.stage == "to pickup" else self.dropoff
        if target is None:
            raise NoSafeRouteError("The mission destination is not set.")
        remaining_energy = (
            self.battery_remaining - BATTERY_RESERVE_PERCENT
        )
        blocked = self.obstacles.unsafe_cells_at(
            self.elapsed_seconds,
            params.birds_enabled,
            params.drones_enabled,
        )
        route = self._search(
            self.current_cell, target, params,
            remaining_energy, blocked,
        )
        self.search_effort += route.expanded_nodes
        self.explored_cells = route.explored
        self.search_trace = route.trace
        return route.path

    def _search(
        self,
        start: Cell,
        goal: Cell,
        params: MissionParameters,
        energy_budget: float,
        blocked: set[Cell],
        *,
        algorithm: str | None = None,
        record_time: bool = True,
    ) -> RoutePlan:
        begun = perf_counter()
        try:
            planner_name = algorithm or params.algorithm
            if planner_name == "Compare All":
                planner_name = "A* Search"
            planners = {
                "A* Search": astar_search,
                "Genetic Algorithm": genetic_search,
                "Simulated Annealing": simulated_annealing_search,
            }
            planner = planners.get(planner_name)
            if planner is None:
                raise NoSafeRouteError(f"Unknown route planner: {planner_name}.")
            return planner(
                self.city,
                start,
                goal,
                weather=params.weather,
                wind_speed_kmh=params.wind_speed_kmh,
                wind_direction=params.wind_direction,
                package_weight_kg=(
                    params.package_weight_kg if self.carries_parcel or start == self.pickup
                    else 0.0
                ),
                battery_budget_percent=energy_budget,
                blocked_cells=blocked,
            )
        finally:
            if record_time:
                self.planner_time_seconds += perf_counter() - begun

    def _cost_for_current_edge(self, target: Cell) -> MovementCost:
        return movement_cost(
            self.current_cell,
            target,
            self.params.weather,
            self.params.wind_speed_kmh,
            self.params.wind_direction,
            self.params.package_weight_kg if self.carries_parcel else 0.0,
        )

    def _edge_is_unsafe(self, target: Cell, duration_seconds: float) -> bool:
        for fraction in (0.0, 0.5, 1.0):
            sample_time = self.elapsed_seconds + duration_seconds * fraction
            unsafe = self.obstacles.unsafe_cells_at(
                sample_time,
                self.params.birds_enabled,
                self.params.drones_enabled,
            )
            if target in unsafe or self.current_cell in unsafe:
                return True
        return False

    def _first_edge_is_safe(self, path: tuple[Cell, ...]) -> bool:
        """True when the drone can start flying the route's first step now."""
        if len(path) < 2:
            return True
        cost = movement_cost(
            self.current_cell, path[1], self.params.weather,
            self.params.wind_speed_kmh, self.params.wind_direction,
            self.params.package_weight_kg if self.carries_parcel else 0.0,
        )
        return not self._edge_is_unsafe(path[1], cost.duration_seconds)

    def _replan(self, reason: str) -> None:
        """Plan a new route and switch to it if it is safe to start now.

        The replanning count only grows when the drone actually adopts a new
        route; failed attempts while waiting are not counted.
        """
        try:
            new_path = self._plan_current_leg(self.params)
        except NoSafeRouteError as error:
            self._wait(f"{reason}; no safe route now. {error}")
            return
        if not self._first_edge_is_safe(new_path):
            self._wait("Waiting for a safe gap around moving obstacles.")
            return
        self.replanning_count += 1
        self.path = new_path
        self.path_index = 0
        self.edge_progress = 0.0
        self.edge_cost = None
        self._edge_elapsed = 0.0
        self._waiting_seconds = 0.0
        self._retry_seconds = 0.0
        self.status = "running"
        self.message = f"Route recalculated: {reason}."

    def _wait(self, message: str) -> None:
        if self.status != "waiting":
            self._waiting_seconds = 0.0
            self._retry_seconds = 0.0
        self.status = "waiting"
        self.message = message

    def _abort(self, message: str) -> None:
        self.status = "aborted"
        self.path = ()
        self.edge_cost = None
        self.message = message

    @staticmethod
    def _settings_signature(params: MissionParameters) -> tuple[object, ...]:
        return (
            params.weather,
            params.wind_speed_kmh,
            params.wind_direction,
            params.birds_enabled,
            params.drones_enabled,
        )

    def _runtime_params(self, live: MissionParameters) -> MissionParameters:
        return MissionParameters(
            package_weight_kg=self.params.package_weight_kg,
            battery_capacity_percent=self.params.battery_capacity_percent,
            weather=live.weather,
            wind_speed_kmh=live.wind_speed_kmh,
            wind_direction=live.wind_direction,
            birds_enabled=live.birds_enabled,
            drones_enabled=live.drones_enabled,
            algorithm=self.params.algorithm,
        )
