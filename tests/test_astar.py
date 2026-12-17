import unittest
from dataclasses import replace

from algorithms.astart import NoSafeRouteError, astar_search
from environment.constraints import movement_cost
from environment.grid import CityGrid
from environment.obstacles import ObstacleField
from simulation.mission import MissionParameters, MissionSimulator


class AStarSearchTests(unittest.TestCase):
    def setUp(self):
        self.city = CityGrid()

    def test_astar_reconstructs_a_cardinal_route_around_static_blocks(self):
        route = astar_search(self.city, (0, 0), (13, 0))
        self.assertEqual(route.path[0], (0, 0))
        self.assertEqual(route.path[-1], (13, 0))
        self.assertGreater(route.expanded_nodes, 0)
        for cell in route.path:
            self.assertTrue(self.city.is_walkable(cell))
            self.assertFalse(self.city.is_building(cell))
            self.assertFalse(self.city.is_restricted(cell))
        for first, second in zip(route.path, route.path[1:]):
            self.assertEqual(
                abs(first[0] - second[0]) + abs(first[1] - second[1]), 1
            )
        self.assertEqual(route.distance_meters, (len(route.path) - 1) * 100)

    def test_temporary_obstacle_safety_buffer_changes_the_route(self):
        baseline = astar_search(self.city, (5, 8), (13, 0))
        temporary_block = baseline.path[len(baseline.path) // 2]
        changed = astar_search(
            self.city, (5, 8), (13, 0), blocked_cells={temporary_block}
        )
        self.assertNotIn(temporary_block, changed.path)
        self.assertNotEqual(baseline.path, changed.path)

    def test_rain_wind_and_payload_change_shared_movement_costs(self):
        start, end = (5, 8), (6, 8)
        clear = movement_cost(start, end, "Clear", 0, "East", 2.0)
        light_rain = movement_cost(start, end, "Light Rain", 0, "East", 2.0)
        moderate_rain = movement_cost(start, end, "Moderate Rain", 0, "East", 2.0)
        tailwind = movement_cost(start, end, "Clear", 48, "East", 2.0)
        headwind = movement_cost(start, end, "Clear", 48, "West", 2.0)
        heavier_load = movement_cost(start, end, "Clear", 0, "East", 4.5)

        self.assertLess(clear.route_cost, light_rain.route_cost)
        self.assertLess(light_rain.route_cost, moderate_rain.route_cost)
        self.assertLess(tailwind.route_cost, headwind.route_cost)
        self.assertLess(clear.energy_percent, heavier_load.energy_percent)
        self.assertLess(tailwind.duration_seconds, headwind.duration_seconds)

        clear_route = astar_search(self.city, (0, 0), (3, 0))
        rainy_route = astar_search(
            self.city, (0, 0), (3, 0), weather="Light Rain"
        )
        tailwind_route = astar_search(
            self.city, (0, 0), (3, 0),
            wind_speed_kmh=48, wind_direction="East",
        )
        headwind_route = astar_search(
            self.city, (0, 0), (3, 0),
            wind_speed_kmh=48, wind_direction="West",
        )
        heavy_package_route = astar_search(
            self.city, (0, 0), (3, 0), package_weight_kg=4.5
        )
        self.assertLess(clear_route.route_cost, rainy_route.route_cost)
        self.assertLess(tailwind_route.route_cost, headwind_route.route_cost)
        self.assertLess(clear_route.route_cost, heavy_package_route.route_cost)

    def test_heavy_rain_overweight_and_insufficient_battery_are_rejected(self):
        with self.assertRaisesRegex(NoSafeRouteError, "Heavy rain"):
            astar_search(self.city, (5, 8), (5, 9), weather="Heavy Rain")
        with self.assertRaisesRegex(NoSafeRouteError, "overweight"):
            astar_search(self.city, (5, 8), (5, 9), package_weight_kg=5.1)
        with self.assertRaisesRegex(NoSafeRouteError, "battery"):
            astar_search(
                self.city, (5, 8), (5, 9), battery_budget_percent=0.1
            )

    def test_birds_and_drones_have_individual_grid_safety_buffers(self):
        field = ObstacleField(self.city)
        for enabled_kind in ("bird", "drone"):
            obstacles = field.obstacles_at(
                40.0, birds_enabled=enabled_kind == "bird",
                drones_enabled=enabled_kind == "drone",
            )
            matching = [item for item in obstacles if item.kind == enabled_kind]
            self.assertTrue(matching)
            unsafe = field.unsafe_cells_at(
                40.0, birds_enabled=enabled_kind == "bird",
                drones_enabled=enabled_kind == "drone",
            )
            for obstacle in matching:
                self.assertIn(obstacle.cell, unsafe)
                self.assertIn((obstacle.cell[0], obstacle.cell[1] + 1), unsafe)


class MissionSimulationTests(unittest.TestCase):
    def setUp(self):
        self.city = CityGrid()
        self.simulator = MissionSimulator(self.city, ObstacleField(self.city))

    def test_overweight_and_insufficient_battery_reject_start(self):
        overweight = replace(MissionParameters(), package_weight_kg=6.0)
        self.assertFalse(self.simulator.start((0, 0), (13, 0), overweight)[0])
        low_battery = replace(MissionParameters(), battery_capacity_percent=10)
        success, message = self.simulator.start((0, 0), (13, 0), low_battery)
        self.assertFalse(success)
        self.assertIn("15% safety reserve", message)

    def test_genetic_and_annealing_planners_complete_missions(self):
        for algorithm in ("Genetic Algorithm", "Simulated Annealing"):
            with self.subTest(algorithm=algorithm):
                params = replace(MissionParameters(), algorithm=algorithm)
                started, message = self.simulator.start((0, 0), (13, 0), params)
                self.assertTrue(started, message)
                heavy_rain = replace(params, weather="Heavy Rain")
                self.simulator.update(0.1, heavy_rain)
                self.assertEqual(self.simulator.status, "waiting")
                self.simulator.update(0.1, params)
                self.assertEqual(self.simulator.status, "running")
                self.assertEqual(self.simulator.params.algorithm, algorithm)
                for _ in range(500):
                    self.simulator.update(0.1, params)
                    if self.simulator.status in ("delivered", "aborted"):
                        break
                self.assertEqual(self.simulator.status, "delivered")
                self.assertIn(algorithm, self.simulator.planner_comparisons)
                self.assertIsNone(
                    self.simulator.planner_comparisons[algorithm].error
                )
                self.simulator.reset()

    def test_flight_time_does_not_depend_on_the_frame_rate(self):
        params = MissionParameters()
        for frames_per_second in (17, 60, 144):
            with self.subTest(fps=frames_per_second):
                self.assertTrue(self.simulator.start((0, 3), (15, 13), params)[0])
                while self.simulator.is_active:
                    self.simulator.update(1 / frames_per_second, params)
                planned = self.simulator.planner_comparisons["A* Search"]
                self.assertAlmostEqual(
                    self.simulator.elapsed_seconds, planned.duration_seconds, places=4
                )

    def test_changing_weather_waits_safely_then_replans(self):
        clear = MissionParameters()
        self.assertTrue(self.simulator.start((0, 0), (13, 0), clear)[0])
        self.simulator.update(0.1, clear)
        heavy = replace(clear, weather="Heavy Rain")
        for _ in range(5):
            self.simulator.update(0.1, heavy)
        self.assertEqual(self.simulator.status, "waiting")
        self.assertIn("heavy rain", self.simulator.message.lower())

        self.simulator.update(0.1, clear)
        self.assertEqual(self.simulator.status, "running")
        self.assertGreater(self.simulator.replanning_count, 0)

    def test_enabling_other_drones_replans_the_active_mission(self):
        clear = MissionParameters()
        self.assertTrue(self.simulator.start((3, 0), (13, 0), clear)[0])
        for _ in range(4):
            self.simulator.update(0.1, clear)
        with_drones = replace(clear, drones_enabled=True)
        for _ in range(20):
            self.simulator.update(0.1, with_drones)
            if self.simulator.replanning_count:
                break
        self.assertGreater(self.simulator.replanning_count, 0)

    def test_resuming_a_safe_wait_does_not_skip_the_pickup(self):
        params = MissionParameters()
        self.assertTrue(self.simulator.start((0, 0), (13, 0), params)[0])
        self.simulator.status = "waiting"
        self.simulator.path = ()
        self.assertTrue(self.simulator.pause())
        self.assertTrue(self.simulator.resume())
        self.assertEqual(self.simulator.status, "waiting")
        self.simulator.update(0.1, params)
        self.assertEqual(self.simulator.stage, "to pickup")
        self.assertFalse(self.simulator.carries_parcel)

    def test_birds_trigger_replanning_and_safety_waiting(self):
        params = replace(MissionParameters(), birds_enabled=True)
        self.assertTrue(self.simulator.start((3, 0), (15, 2), params)[0])
        for _ in range(500):
            self.simulator.update(0.1, params)
            if self.simulator.status in ("delivered", "aborted"):
                break
        self.assertEqual(self.simulator.status, "delivered")
        self.assertGreater(self.simulator.replanning_count, 0)
        self.assertEqual(self.simulator.collisions, 0)

    def test_all_constraints_combined_and_actual_delivery_metrics(self):
        params = MissionParameters(
            package_weight_kg=4.5,
            battery_capacity_percent=100.0,
            weather="Moderate Rain",
            wind_speed_kmh=35,
            wind_direction="West",
            birds_enabled=True,
            drones_enabled=True,
        )
        self.assertTrue(self.simulator.start((3, 0), (15, 13), params)[0])
        carried_parcel = False
        for _ in range(500):
            self.simulator.update(0.1, params)
            carried_parcel = carried_parcel or self.simulator.carries_parcel
            if self.simulator.status in ("delivered", "aborted"):
                break

        result = self.simulator.result
        self.assertEqual(self.simulator.status, "delivered", self.simulator.message)
        self.assertTrue(carried_parcel)
        self.assertFalse(self.simulator.carries_parcel)
        self.assertTrue(result.delivery_success)
        self.assertGreater(result.distance_meters, 0)
        self.assertGreater(result.route_cost, 0)
        self.assertGreater(result.battery_consumed_percent, 0)
        self.assertGreater(result.planner_time_seconds, 0)
        self.assertGreater(result.delivery_time_minutes, 0)
        self.assertGreater(result.delivery_time_minutes, 1)
        self.assertGreater(result.replanning_count, 0)
        self.assertEqual(result.collisions, 0)


if __name__ == "__main__":
    unittest.main()
