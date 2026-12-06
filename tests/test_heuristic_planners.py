import unittest

from algorithms.annealing import simulated_annealing_search
from algorithms.astart import astar_search, replay_state
from algorithms.genetic import genetic_search
from algorithms.routes import NoSafeRouteError
from environment.constraints import movement_cost
from environment.grid import CityGrid


class HeuristicPlannerTests(unittest.TestCase):
    def setUp(self):
        self.city = CityGrid()
        self.planners = (
            genetic_search,
            simulated_annealing_search,
        )

    def test_planners_find_valid_routes_around_temporary_blocks(self):
        baseline = astar_search(self.city, (0, 0), (13, 0))
        blocked_cell = baseline.path[len(baseline.path) // 2]

        for planner in self.planners:
            with self.subTest(planner=planner.__name__):
                route = planner(
                    self.city,
                    (0, 0),
                    (13, 0),
                    weather="Light Rain",
                    wind_speed_kmh=24,
                    wind_direction="South",
                    package_weight_kg=2.0,
                    battery_budget_percent=85.0,
                    blocked_cells={blocked_cell},
                )
                self.assertEqual(route.path[0], (0, 0))
                self.assertEqual(route.path[-1], (13, 0))
                self.assertNotIn(blocked_cell, route.path)
                self.assertEqual(len(route.path), len(set(route.path)))
                self.assertTrue(all(self.city.is_walkable(cell) for cell in route.path))
                self.assertTrue(
                    all(
                        abs(first[0] - second[0]) + abs(first[1] - second[1]) == 1
                        for first, second in zip(route.path, route.path[1:])
                    )
                )
                self.assertLessEqual(route.energy_percent, 85.0)
                measured_cost = sum(
                    movement_cost(
                        first, second, "Light Rain", 24, "South", 2.0
                    ).route_cost
                    for first, second in zip(route.path, route.path[1:])
                )
                self.assertAlmostEqual(route.route_cost, measured_cost)

    def test_planners_report_search_effort_and_astar_explored_cells(self):
        astar = astar_search(self.city, (0, 0), (13, 0))
        self.assertEqual(len(astar.explored), astar.expanded_nodes)
        self.assertEqual(len(set(astar.explored)), len(astar.explored))
        self.assertIn((0, 0), astar.explored)
        for planner in self.planners:
            with self.subTest(planner=planner.__name__):
                route = planner(self.city, (0, 0), (13, 0))
                self.assertGreater(route.expanded_nodes, 0)
                self.assertEqual(route.explored, ())
                self.assertGreaterEqual(route.route_cost, astar.route_cost - 1e-9)

    def test_astar_trace_replays_each_decision_in_priority_order(self):
        for seed in (None, 1234, 5555):
            city = CityGrid(seed)
            goal = max(
                ((col, row) for col in range(city.columns) for row in range(city.rows)
                 if city.is_walkable((col, row)) and city.location_error((col, row)) is None),
                key=lambda cell: cell[0] + cell[1],
            )
            route = astar_search(
                city, (0, 0), goal, weather="Light Rain", wind_speed_kmh=30,
                wind_direction="East", package_weight_kg=3.0,
            )
            trace = route.trace
            with self.subTest(seed=seed):
                self.assertEqual(trace.steps[0].node.cell, (0, 0))
                self.assertTrue(trace.steps[-1].is_goal)
                self.assertEqual(trace.steps[-1].node.cell, goal)
                self.assertAlmostEqual(trace.steps[-1].node.g, route.route_cost)
                self.assertEqual(len(trace.steps) - 1, route.expanded_nodes)
                for index, step in enumerate(trace.steps):
                    state = replay_state(trace, index)
                    # The expanded cell is always the lowest (f, cell) in the open list.
                    self.assertEqual(state.candidates[0].cell, step.node.cell)
                    self.assertAlmostEqual(step.node.f, step.node.g + step.node.h)
                    self.assertNotIn(step.node.cell, state.closed)

    def test_planners_reject_unsafe_conditions_and_insufficient_battery(self):
        for planner in self.planners:
            with self.subTest(planner=planner.__name__, case="rain"):
                with self.assertRaisesRegex(NoSafeRouteError, "Heavy rain"):
                    planner(
                        self.city, (5, 4), (6, 4), weather="Heavy Rain"
                    )
            with self.subTest(planner=planner.__name__, case="battery"):
                with self.assertRaisesRegex(NoSafeRouteError, "battery"):
                    planner(
                        self.city, (5, 4), (6, 4),
                        battery_budget_percent=0.1,
                    )


if __name__ == "__main__":
    unittest.main()
