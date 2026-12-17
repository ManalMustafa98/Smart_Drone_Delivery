import os
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

from environment.grid import CityGrid, project_grid_cell, screen_to_grid
from gui.state import Configuration


class TopDownCoordinateTests(unittest.TestCase):
    def test_cell_centers_round_trip(self):
        origin = (410.0, 120.0)
        for col in range(14):
            for row in range(12):
                point = project_grid_cell((col, row), origin, 44.0, 22.0)
                self.assertEqual(
                    screen_to_grid(point, origin, 44.0, 22.0, 14, 12),
                    (col, row),
                )

    def test_point_outside_city_has_no_cell(self):
        self.assertIsNone(
            screen_to_grid((-500.0, -500.0), (0.0, 0.0), 40.0, 20.0, 14, 12)
        )

    def test_grid_coordinates_round_trip_after_rotation_and_aspect_scaling(self):
        origin = (410.0, 120.0)
        for rotation in (0, 45, 90, 180, 270):
            for tilt in (0.2, 0.5, 1.0):
                for col in range(16):
                    for row in range(14):
                        point = project_grid_cell(
                            (col, row), origin, 44.0, 44.0 * tilt, rotation
                        )
                        self.assertEqual(
                            screen_to_grid(
                                point, origin, 44.0, 44.0 * tilt,
                                16, 14, rotation,
                            ),
                            (col, row),
                        )


class MissionSelectionTests(unittest.TestCase):
    def setUp(self):
        self.city = CityGrid()
        self.config = Configuration()

    def test_buildings_and_restricted_cells_are_not_selectable(self):
        self.assertEqual((self.city.columns, self.city.rows), (16, 14))
        self.assertGreaterEqual(len(self.city.buildings), 13)
        self.assertIn("house", {building.kind for building in self.city.buildings})
        self.assertIn("warehouse", {building.kind for building in self.city.buildings})
        building_cells = set()
        for building in self.city.buildings:
            self.assertTrue(all(self.city.in_bounds(cell) for cell in building.cells()))
            self.assertTrue(all(not self.city.is_road(cell) for cell in building.cells()))
            self.assertTrue(building_cells.isdisjoint(building.cells()))
            building_cells.update(building.cells())

        building_cell = next(iter(self.city.buildings[0].cells()))
        restricted_cell = next(iter(self.city.restricted_zones[0].cells()))
        self.assertFalse(self.config.choose_location("pickup", building_cell, self.city)[0])
        self.assertFalse(self.config.choose_location("pickup", restricted_cell, self.city)[0])
        self.assertTrue(all(self.city.is_walkable(cell) for cell in self.city.trees))
        self.assertTrue(all(not self.city.is_road(cell) for cell in self.city.trees))

    def test_outside_and_identical_locations_are_rejected(self):
        self.assertFalse(self.config.choose_location("pickup", None, self.city)[0])
        valid_cell = next(
            (col, row)
            for row in range(self.city.rows)
            for col in range(self.city.columns)
            if self.city.is_walkable((col, row))
        )
        self.assertTrue(self.config.choose_location("pickup", valid_cell, self.city)[0])
        self.assertFalse(
            self.config.choose_location("dropoff", valid_cell, self.city)[0]
        )

    def test_shuffled_layouts_are_valid_connected_and_repeatable(self):
        default_cells = {cell for b in self.city.buildings for cell in b.cells()}
        layouts = set()
        for seed in range(1, 61):
            with self.subTest(seed=seed):
                city = CityGrid(seed)
                self.assertEqual(city.seed, seed)
                self.assertTrue(city.is_walkable((0, 0)))
                self.assertGreaterEqual(len(city.buildings), 8)
                self.assertEqual(len(city.restricted_zones), 1)
                blocked = set()
                for item in (*city.buildings, *city.restricted_zones):
                    cells = item.cells()
                    self.assertTrue(blocked.isdisjoint(cells))
                    self.assertTrue(all(city.in_bounds(c) and not city.is_road(c) for c in cells))
                    blocked |= cells
                open_cells = {
                    (c, r) for c in range(city.columns) for r in range(city.rows)
                    if city.is_walkable((c, r))
                }
                reached, frontier = {(0, 0)}, [(0, 0)]
                while frontier:
                    c, r = frontier.pop()
                    for n in ((c + 1, r), (c - 1, r), (c, r + 1), (c, r - 1)):
                        if n in open_cells and n not in reached:
                            reached.add(n)
                            frontier.append(n)
                self.assertEqual(reached, open_cells)
                self.assertEqual(
                    [b.cells() for b in CityGrid(seed).buildings],
                    [b.cells() for b in city.buildings],
                )
                layouts.add(frozenset(blocked))
        self.assertGreater(len(layouts), 50)
        self.assertNotIn(frozenset(default_cells), layouts)

    def test_reset_restores_initial_configuration(self):
        self.config.choose_location("pickup", (0, 0), self.city)
        self.config.package_weight = 5.5
        self.config.battery_capacity = 65
        self.config.weather = "Heavy Rain"
        self.config.moving_birds = True
        self.config.reset()
        self.assertEqual(self.config, Configuration())


class DashboardInteractionTests(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame
        from gui.dashboard import DronePlannerApp

        self.pygame = pygame
        self.app = DronePlannerApp()
        self.app._draw()

    def tearDown(self):
        self.pygame.quit()

    def _hitbox(self, key):
        return next(rect for hit_key, rect in self.app.hitboxes if hit_key == key)

    def _labels(self, method, *args):
        with patch.object(self.app, "_text", wraps=self.app._text) as draw_text:
            method(*args)
        return [call.args[1] for call in draw_text.call_args_list]

    def _click_cell(self, cell):
        point = project_grid_cell(
            cell, self.app.map_origin, self.app.tile_width, self.app.tile_height
        )
        self.app._handle_click((round(point[0]), round(point[1])))

    def _fly_until_done(self, limit=2000):
        for _ in range(limit):
            self.app._update_simulation(0.1)
            if self.app.simulator.status in ("delivered", "aborted"):
                break

    def test_weather_and_dynamic_visuals_render_when_enabled(self):
        self.app.config.weather = "Heavy Rain"
        self.app.config.wind_speed = 24
        self.app.config.wind_direction = "North-East"
        self.app.config.moving_birds = True
        self.app.config.other_drones = True
        labels = self._labels(self.app._draw)
        self.assertIn("Heavy rain grounds the drone", labels)
        self.assertIn("North-East", labels)
        self.assertTrue(self.app.config.moving_birds)
        self.assertTrue(self.app.config.other_drones)

    def test_setup_panel_credits_the_developers(self):
        self.assertNotIn("DEVELOPED BY", self._labels(self.app._draw_header))
        labels = self._labels(self.app._draw_settings, self.app._layout()["settings"])
        self.assertIn("DEVELOPED BY", labels)
        credits = "  ·  ".join(label for label in labels if "Qumail" in label or "Manal" in label)
        for name in ("Qumail AunAli", "Kiran Zehra", "Manal Mustafa"):
            self.assertIn(name, credits)

    def test_initial_drone_starts_at_a_walkable_map_corner(self):
        self.assertEqual(self.app.simulator.start_cell, (0, 0))
        self.assertEqual(self.app.simulator.position, (0.0, 0.0))
        self.assertTrue(self.app.city.is_walkable(self.app.simulator.start_cell))

    def test_map_uses_square_cells_inside_the_map_panel_without_rotation(self):
        self.assertFalse(hasattr(self.app, "camera_rotation"))
        self.assertEqual(self.app.tile_width, self.app.tile_height)
        self.assertTrue(self.app.map_view_rect.contains(self.app.grid_rect))
        self.assertTrue(self.app._layout()["map"].contains(self.app.map_view_rect))
        self.app._set_selection_mode("pickup")
        self._click_cell((13, 0))
        self.assertEqual(self.app.config.pickup, (13, 0))

    def test_hover_details_report_cell_type_and_costs(self):
        building_cell = next(iter(self.app.city.buildings[0].cells()))
        building_details = self.app._hover_details(building_cell, False)
        self.assertIn("building", building_details[0].lower())
        self.assertIn("Blocked for flight", building_details)

        open_details = self.app._hover_details((5, 4), True)
        self.assertTrue(any(line.startswith("Avg. step cost:") for line in open_details))

        self.app.config.algorithm = "A* Search"
        started, _ = self.app.simulator.start(
            (3, 3), (13, 0), self.app._mission_parameters()
        )
        self.assertTrue(started)
        route_cell = self.app.simulator.path[1]
        route_details = self.app._hover_details(route_cell, True)
        self.assertTrue(any(line.startswith("On route · step cost:") for line in route_details))
        self.assertTrue(any(line.startswith("A* expanded: g ") for line in route_details))
        self.assertTrue(any(line.startswith("Reached from") for line in route_details))

    def test_explain_astar_replays_the_search_step_by_step(self):
        self.app._activate("explain")
        self.assertFalse(self.app.explain_active)  # pickup is required first
        self.assertTrue(self.app.notice_is_error)

        self.app.config.pickup = (7, 7)
        self.app.config.dropoff = (14, 13)
        self.app._draw()
        self.app._handle_click(self._hitbox("explain").center)
        self.assertTrue(self.app.explain_active)
        self.assertIsNotNone(self.app.explain_trace)
        self.assertEqual(self.app.explain_trace.goal, (7, 7))
        self.assertEqual(self.app.explain_step, 0)

        labels = self._labels(self.app._draw)
        self.assertIn("A* step by step", labels)
        self.assertIn("Expand cell (0, 0)", labels)
        self.assertNotIn("Algorithm comparison", labels)

        self.app._handle_key(self.pygame.K_RIGHT)
        self.app._handle_key(self.pygame.K_RIGHT)
        self.assertEqual(self.app.explain_step, 2)
        self.app._handle_key(self.pygame.K_LEFT)
        self.assertEqual(self.app.explain_step, 1)
        self.app._draw()
        self.app._handle_click(self._hitbox("explain_last").center)
        last = len(self.app.explain_trace.steps) - 1
        self.assertEqual(self.app.explain_step, last)
        self.assertIn("Goal reached at (7, 7)", self._labels(self.app._draw))

        self.app._handle_click(self._hitbox("explain_first").center)
        self.app._handle_click(self._hitbox("explain_play").center)
        self.assertTrue(self.app.explain_playing)
        self.app._update_simulation(1.0)
        self.assertGreater(self.app.explain_step, 0)

        seek = self._hitbox("explain_seek")
        self.app._handle_click((seek.right - 1, seek.centery))
        self.assertEqual(self.app.explain_step, last)
        self.app.active_slider = None

        # Hovering a cell shows its values at the current step.
        state, closed, open_nodes = self.app._explain_view()
        expanded_cell = next(cell for cell in closed if cell != (0, 0))
        details = self.app._hover_details(expanded_cell, True)
        self.assertTrue(any(line.startswith("A* expanded: g ") for line in details))

        self.app._draw()
        self.app._handle_click(self._hitbox("explain_leg:2").center)
        self.assertEqual(self.app.explain_trace.start, (7, 7))
        self.assertEqual(self.app.explain_trace.goal, (14, 13))

        self.app.config.weather = "Moderate Rain"
        self.app._draw()
        self.assertEqual(self.app.explain_step, 0)  # settings changed: search re-run

        self.app._handle_key(self.pygame.K_ESCAPE)
        self.assertFalse(self.app.explain_active)
        self.assertIn("Algorithm comparison", self._labels(self.app._draw))

    def test_explain_pauses_a_running_delivery(self):
        self.app.config.algorithm = "A* Search"
        self.app.config.pickup = (3, 3)
        self.app.config.dropoff = (13, 0)
        self.app._activate("start")
        self.app._update_simulation(0.5)
        position = self.app.simulator.position
        self.app._activate("explain")
        self.assertEqual(self.app.simulator.status, "paused")
        self.app._update_simulation(2.0)
        self.assertEqual(self.app.simulator.position, position)
        self.app._activate("resume")
        self.assertFalse(self.app.explain_active)
        self.assertEqual(self.app.simulator.status, "running")

    def test_comparison_lists_every_algorithm_and_presentation_metrics(self):
        self.app._draw()
        labels = self._labels(self.app._draw_comparison, self.pygame.Rect(0, 0, 420, 640))
        self.assertIn("Algorithm comparison", labels)
        for metric in (
            "Route cost", "Distance", "Battery used", "Flight time",
            "Planning time", "Search effort", "Replans", "Result",
        ):
            self.assertIn(metric, labels)
        self.assertIn("Start Compare All to fill the table", labels)

        live_labels = self._labels(self.app._draw_live_mission, self.pygame.Rect(0, 0, 420, 240))
        for label in ("Live mission", "Battery remaining", "Sim time", "Replans"):
            self.assertIn(label, live_labels)

    def test_astar_controls_run_pause_resume_reset_and_render_results(self):
        from gui.dashboard import ASTAR_COLOR

        self.app._handle_click(self._hitbox("algo:A* Search").center)
        self.assertEqual(self.app.config.algorithm, "A* Search")
        self.app.config.choose_location("pickup", (3, 3), self.app.city)
        self.app.config.choose_location("dropoff", (13, 0), self.app.city)
        self.app._draw()

        self.app._handle_click(self._hitbox("start").center)
        self.assertEqual(self.app.simulator.status, "running")
        self.assertTrue(self.app._show_explored_cells())
        self.app._draw()
        self.app._handle_click(self._hitbox("pause").center)
        self.assertEqual(self.app.simulator.status, "paused")
        self.app._draw()
        self.app._handle_click(self._hitbox("resume").center)
        self.assertEqual(self.app.simulator.status, "running")

        self.app._activate("reset_sim")
        self.assertEqual(self.app.simulator.status, "idle")
        self.assertEqual(self.app.config.pickup, (3, 3))
        self.app._activate("start")
        for _ in range(20):
            self.app._update_simulation(0.1)
        self.app._draw()
        with patch.object(self.pygame.draw, "lines", wraps=self.pygame.draw.lines) as draw_lines:
            self.app._draw_route()
        self.assertTrue(any(call.args[1] == ASTAR_COLOR for call in draw_lines.call_args_list))

        self._fly_until_done()
        self.assertEqual(self.app.simulator.status, "delivered")
        self.assertTrue(self.app.simulator.result.delivery_success)
        self.assertFalse(self.app.simulator.carries_parcel)
        self.app._draw()
        self.assertIn("start", {key for key, _ in self.app.hitboxes})

    def test_single_algorithm_table_shows_only_the_algorithm_that_flew(self):
        self.app._handle_click(self._hitbox("algo:Genetic Algorithm").center)
        self.assertEqual(self.app.config.algorithm, "Genetic Algorithm")
        self.app.config.choose_location("pickup", (0, 0), self.app.city)
        self.app.config.choose_location("dropoff", (13, 0), self.app.city)
        self.app._activate("start")
        self.assertEqual(self.app.simulator.status, "running")
        self.assertEqual(self.app.simulator.params.algorithm, "Genetic Algorithm")

        labels = self._labels(self.app._draw_comparison, self.pygame.Rect(0, 0, 420, 640))
        self.assertIn("flying", labels)
        self.assertEqual(labels.count("not run"), 2)
        self.assertEqual(set(self.app.simulator.planner_comparisons), {"Genetic Algorithm"})
        self.assertFalse(any(label.endswith((" m", "%")) for label in labels))

        self._fly_until_done()
        self.assertEqual(self.app.simulator.status, "delivered")
        result = self.app.simulator.result
        self.assertGreater(result.search_effort, 0)
        labels = self._labels(self.app._draw_comparison, self.pygame.Rect(0, 0, 420, 640))
        self.assertIn("measured", labels)
        self.assertIn("Done", labels)
        self.assertEqual(labels.count("Not run"), 2)
        self.assertIn(f"{result.battery_consumed_percent:.1f}%", labels)
        self.assertEqual(labels.count(f"{result.battery_consumed_percent:.1f}%"), 1)
        findings = self.app._insight_lines()
        self.assertTrue(findings[0].startswith("Genetic Algorithm delivered"))
        self.assertIn("Compare All", findings[-1])

    def test_locked_controls_during_flight(self):
        self.app.config.algorithm = "A* Search"
        self.app.config.choose_location("pickup", (0, 0), self.app.city)
        self.app.config.choose_location("dropoff", (13, 0), self.app.city)
        self.app._activate("start")
        self.app._draw()
        keys = {key for key, _ in self.app.hitboxes}
        self.assertNotIn("algo:Genetic Algorithm", keys)
        self.assertNotIn("set_pickup", keys)
        self.assertNotIn("weight", keys)
        self.assertIn("wind_speed", keys)
        self.app._activate("algo:Genetic Algorithm")
        self.assertEqual(self.app.config.algorithm, "A* Search")
        self.assertTrue(self.app.notice_is_error)

    def test_start_is_clickable_and_explains_missing_setup(self):
        self.assertIn("start", {key for key, _ in self.app.hitboxes})
        self.app._activate("start")
        self.assertEqual(self.app.simulator.status, "idle")
        self.assertIn("pickup and drop-off", self.app.notice)

        self.app.config.choose_location("pickup", (0, 0), self.app.city)
        self.app.config.choose_location("dropoff", (13, 0), self.app.city)
        self.app._activate("start")
        self.assertIn("Compare All 1/3", self.app.notice)
        self.assertEqual(self.app.simulator.status, "running")
        self.assertEqual(self.app.simulator.params.algorithm, "A* Search")
        self.assertEqual(set(self.app.simulator.planner_comparisons), {"A* Search"})
        labels = self._labels(self.app._draw_comparison, self.pygame.Rect(0, 0, 420, 640))
        self.assertIn("flying", labels)
        self.assertEqual(labels.count("queued"), 2)

    def test_compare_all_runs_each_planner_and_updates_the_header(self):
        self.app.config.choose_location("pickup", (0, 0), self.app.city)
        self.app.config.choose_location("dropoff", (13, 0), self.app.city)
        self.app._activate("start")

        for expected_index, algorithm in enumerate(
            ("A* Search", "Genetic Algorithm", "Simulated Annealing")
        ):
            self.assertTrue(self.app.compare_all_running)
            self.assertEqual(self.app.compare_all_index, expected_index)
            self.assertEqual(self.app.simulator.params.algorithm, algorithm)
            self.assertEqual(self.app.simulator.current_cell, (0, 0))
            self.assertEqual(self.app.simulator.traveled_cells, [(0, 0)])
            header_labels = self._labels(self.app._draw_header)
            self.assertIn(f"RUN {expected_index + 1}/3 • {algorithm}", header_labels)

            for _ in range(2000):
                self.app._update_simulation(0.1)
                if (
                    not self.app.compare_all_running
                    or self.app.compare_all_index > expected_index
                ):
                    break
            self.assertIn(algorithm, self.app.compare_all_results)
            self.assertIsNone(self.app.compare_all_results[algorithm].error)
            self.assertTrue(self.app.compare_all_results[algorithm].measured)

        self.assertFalse(self.app.compare_all_running)
        self.assertEqual(self.app.simulator.status, "delivered")
        self.assertIn("Compare All complete", self.app.notice)
        self.assertEqual(len(self.app.compare_all_paths), 3)
        self.assertTrue(self.app._compare_all_finished())
        labels = self._labels(self.app._draw_comparison, self.pygame.Rect(0, 0, 420, 640))
        self.assertEqual(labels.count("Done"), 3)
        findings = self.app._insight_lines()
        self.assertTrue("delivered fastest" in findings[0] or "same time" in findings[0])
        self.assertFalse(any("route cost" in line for line in findings))
        self.app._draw()

    def test_shuffle_map_button_changes_layout_and_reset_all_restores_it(self):
        original = {cell for b in self.app.city.buildings for cell in b.cells()}
        self.app.config.choose_location("pickup", (0, 0), self.app.city)
        self.app._handle_click(self._hitbox("shuffle_map").center)
        self.assertIsNotNone(self.app.city.seed)
        shuffled = {cell for b in self.app.city.buildings for cell in b.cells()}
        self.assertNotEqual(original, shuffled)
        self.assertIs(self.app.simulator.city, self.app.city)
        self.assertIs(self.app.obstacles.city, self.app.city)
        self.assertEqual(self.app.config.pickup, (0, 0))
        self.assertIn("Map shuffled", self.app.notice)
        labels = self._labels(self.app._draw)
        self.assertTrue(any(f"Layout #{self.app.city.seed}" in label for label in labels))

        # A location that becomes blocked by the new layout is cleared.
        blocked_cell = next(iter(self.app.city.buildings[0].cells()))
        self.app.config.dropoff = blocked_cell
        self.app._shuffle_map(self.app.city.seed)
        self.assertIsNone(self.app.config.dropoff)
        self.assertIn("set it again", self.app.notice)

        # The new map is flyable end to end.
        dropoff = next(
            (c, r) for r in range(self.app.city.rows - 1, -1, -1)
            for c in range(self.app.city.columns - 1, -1, -1)
            if self.app.city.is_walkable((c, r))
        )
        self.app.config.choose_location("dropoff", dropoff, self.app.city)
        self.app.config.algorithm = "A* Search"
        self.app._activate("start")
        self.app._draw()
        self.assertNotIn("shuffle_map", {key for key, _ in self.app.hitboxes})
        self._fly_until_done()
        self.assertEqual(self.app.simulator.status, "delivered")

        self.app._activate("reset")
        self.assertIsNone(self.app.city.seed)
        self.assertEqual(original, {cell for b in self.app.city.buildings for cell in b.cells()})

    def test_simulated_annealing_selection_starts_mission(self):
        self.app._activate("algo:Simulated Annealing")
        self.app.config.choose_location("pickup", (0, 0), self.app.city)
        self.app.config.choose_location("dropoff", (13, 0), self.app.city)
        self.app._activate("start")
        self.assertEqual(self.app.simulator.status, "running")
        self.assertEqual(self.app.simulator.params.algorithm, "Simulated Annealing")

    def test_map_clicks_select_locations_and_reject_blocked_cells(self):
        self.app._handle_click(self._hitbox("set_pickup").center)
        self.assertEqual(self.app.selection_mode, "pickup")
        self.app._draw()
        self._click_cell((0, 0))
        self.assertEqual(self.app.config.pickup, (0, 0))

        self.app._set_selection_mode("dropoff")
        self.app._draw()
        self._click_cell(next(iter(self.app.city.buildings[0].cells())))
        self.assertIsNone(self.app.config.dropoff)
        self.assertIn("building", self.app.notice)

        self._click_cell(next(iter(self.app.city.restricted_zones[0].cells())))
        self.assertIsNone(self.app.config.dropoff)
        self.assertIn("no-fly", self.app.notice)

        self.app._handle_click((2, 2))
        self.assertIsNone(self.app.config.dropoff)
        self.assertIn("inside the city map", self.app.notice)

        self._click_cell((13, 0))
        self.assertEqual(self.app.config.dropoff, (13, 0))

        self.app._set_selection_mode("pickup")
        self._click_cell((13, 0))
        self.assertEqual(self.app.config.pickup, (0, 0))
        self.assertIn("must be different", self.app.notice)

    def test_settings_controls_and_reset(self):
        weight = self._hitbox("weight")
        self.app._handle_click((weight.right - 2, weight.centery))
        self.assertGreater(self.app.config.package_weight, 5.0)
        self.app._draw()
        labels = self._labels(self.app._draw)
        self.assertTrue(any("drone limit" in label for label in labels))

        self.app._handle_click(self._hitbox("weather:Light Rain").center)
        self.assertEqual(self.app.config.weather, "Light Rain")
        self.app._handle_click(self._hitbox("wind_next").center)
        self.assertEqual(self.app.config.wind_direction, "North-East")
        self.app._handle_click(self._hitbox("wind_prev").center)
        self.app._handle_click(self._hitbox("wind_prev").center)
        self.assertEqual(self.app.config.wind_direction, "North-West")
        self.app._handle_click(self._hitbox("birds").center)
        self.assertTrue(self.app.config.moving_birds)
        self.app._handle_click(self._hitbox("other_drones").center)
        self.assertTrue(self.app.config.other_drones)

        self.app._draw()
        self.app._handle_click(self._hitbox("reset").center)
        self.assertEqual(self.app.config, Configuration())
        self.app._draw()
        setting_keys = {key for key, _ in self.app.hitboxes}
        self.assertIn("start", setting_keys)
        self.assertNotIn("pause", setting_keys)
        self.assertNotIn("reset_sim", setting_keys)

    def test_auto_size_and_layout_at_common_resolutions(self):
        desktop_width, desktop_height = self.pygame.display.get_desktop_sizes()[0]
        initial_width, initial_height = self.app._initial_window_size()
        self.assertLessEqual(initial_width, desktop_width)
        self.assertLessEqual(initial_height, desktop_height)

        for width, height in dict.fromkeys(
            ((1920, 1080), (1366, 768), (1280, 800), (1024, 768))
        ):
            with self.subTest(resolution=(width, height)):
                self.app.screen = self.pygame.display.set_mode(
                    (width, height), self.pygame.RESIZABLE
                )
                self.app._draw()
                panels = self.app._layout()
                self.assertLessEqual(panels["compare"].right, width)
                self.assertEqual(panels["compare"].top, panels["map"].top)
                self.assertEqual(panels["compare"].height, panels["map"].height)
                self.assertGreater(self.app.tile_width, 10)
                self.assertTrue(all(
                    self.app.settings_viewport.contains(rect)
                    for key, rect in self.app.hitboxes if key not in ("shuffle_map", "explain")
                ))
                self.assertTrue(self.app._layout()["map"].contains(self._hitbox("shuffle_map")))
                if width >= 1280:
                    self.assertLessEqual(
                        self.app.settings_content_height,
                        self.app.settings_viewport.height,
                    )
                self.app._set_selection_mode("pickup")
                self._click_cell((13, 0))
                self.assertEqual(self.app.config.pickup, (13, 0))
                self.app.config.reset()

    def test_mouse_selection_uses_new_coordinates_after_resize_event(self):
        self.pygame.event.clear()
        self.app.selection_mode = "pickup"
        self.app.screen = self.pygame.display.set_mode((1024, 768), self.pygame.RESIZABLE)
        self.app._draw()

        self.app.screen = self.pygame.display.set_mode((1366, 768), self.pygame.RESIZABLE)
        self.app._draw()
        point = project_grid_cell(
            (13, 0), self.app.map_origin, self.app.tile_width, self.app.tile_height
        )

        self.app.screen = self.pygame.display.set_mode((1024, 768), self.pygame.RESIZABLE)
        self.pygame.event.post(
            self.pygame.event.Event(self.pygame.VIDEORESIZE, {"w": 1366, "h": 768})
        )
        self.pygame.event.post(
            self.pygame.event.Event(
                self.pygame.MOUSEBUTTONDOWN,
                {"button": 1, "pos": (round(point[0]), round(point[1]))},
            )
        )
        self.pygame.event.post(self.pygame.event.Event(self.pygame.QUIT))
        self.app.run()
        self.assertEqual(self.app.config.pickup, (13, 0))

    def test_event_loop_starts_and_exits_cleanly(self):
        self.pygame.event.post(self.pygame.event.Event(self.pygame.QUIT))
        self.app.run()
        self.assertFalse(self.pygame.display.get_init())

    def test_main_entry_point_renders_application(self):
        from gui.dashboard import DronePlannerApp

        def render_once(app):
            app._draw()
            self.pygame.quit()

        with patch.object(DronePlannerApp, "run", render_once):
            runpy.run_module("gui.main", run_name="__main__", alter_sys=True)
        self.assertFalse(self.pygame.display.get_init())

    def test_project_root_launcher_renders_application(self):
        from gui.dashboard import DronePlannerApp

        def render_once(app):
            app._draw()
            self.pygame.quit()

        entry_point = Path(__file__).resolve().parents[1] / "main.py"
        with patch.object(DronePlannerApp, "run", render_once):
            runpy.run_path(str(entry_point), run_name="__main__")
        self.assertFalse(self.pygame.display.get_init())


if __name__ == "__main__":
    unittest.main()
