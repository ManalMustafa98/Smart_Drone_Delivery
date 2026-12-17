"""Pygame dashboard for comparing A*, Genetic Algorithm and Simulated Annealing.

Layout (left to right):
    * Mission setup  - numbered steps: algorithm, mission, conditions,
                       obstacles and run controls.
    * City map       - the grid, routes, obstacles and a status bar.
    * Analytics      - live mission telemetry, the algorithm comparison
                       table, bar charts and an automatic key finding.
"""

from __future__ import annotations

import ctypes
import os
import random
import sys
from math import sin
from pathlib import Path

import pygame

from algorithms.astart import AStarTrace, NodeRecord, ReplayState, astar_search, replay_state
from algorithms.routes import NoSafeRouteError, RoutePlan
from environment.constraints import (
    BATTERY_RESERVE_PERCENT,
    MAX_PACKAGE_WEIGHT_KG,
    movement_cost,
    validate_package_weight,
)
from environment.grid import (
    Building,
    Cell,
    CityGrid,
    Point,
    project_grid_cell,
    project_grid_vertex,
    screen_to_grid,
)
from environment.obstacles import ObstacleField
from simulation.mission import MissionParameters, MissionSimulator, PlannerComparison
from .state import Configuration

# --------------------------------------------------------------------------
# Theme: semi-dark slate surfaces with one colour per algorithm.
# --------------------------------------------------------------------------
BG = (15, 21, 31)
SURFACE = (24, 32, 45)
SURFACE_2 = (32, 42, 58)
SURFACE_3 = (44, 57, 77)
BORDER = (52, 65, 86)
TEXT = (232, 237, 244)
MUTED = (152, 165, 186)
SUBTLE = (106, 120, 142)

# Algorithm colours (validated categorical palette for dark surfaces).
ASTAR_COLOR = (51, 140, 237)
GA_COLOR = (231, 102, 36)
SA_COLOR = (0, 168, 136)
ALGORITHM_COLORS = {
    "A* Search": ASTAR_COLOR,
    "Genetic Algorithm": GA_COLOR,
    "Simulated Annealing": SA_COLOR,
    "Compare All": (203, 213, 225),
}

# Map markers use hues that are not algorithm colours.
DEPOT_COLOR = (226, 232, 240)
PICKUP_COLOR = (226, 77, 139)
DROPOFF_COLOR = (152, 135, 239)
NO_FLY_COLOR = (235, 98, 99)

# Status colours (always shown with a text label, never colour alone).
SUCCESS = (74, 222, 128)
WARNING = (251, 191, 36)
DANGER = (248, 113, 113)
INFO = (125, 180, 245)

MAP_GROUND = (47, 60, 78)
MAP_ROAD = (33, 43, 58)
MAP_GRID_LINE = (40, 52, 69)
OBSTACLE_COLOR = (203, 213, 225)

DEVELOPERS = ("Qumail AunAli", "Kiran Zehra", "Manal Mustafa")

ALGORITHMS = ("A* Search", "Genetic Algorithm", "Simulated Annealing", "Compare All")
COMPARE_ALGORITHMS = ("A* Search", "Genetic Algorithm", "Simulated Annealing")
SHORT_NAMES = {
    "A* Search": "A*",
    "Genetic Algorithm": "GA",
    "Simulated Annealing": "SA",
    "Compare All": "All",
}
BUTTON_NAMES = {
    "A* Search": "A* Search",
    "Genetic Algorithm": "Genetic",
    "Simulated Annealing": "Annealing",
    "Compare All": "Compare All",
}
ALGORITHM_INFO = {
    "A* Search": (
        "Expands the cell with the lowest f = g + h. The Manhattan heuristic "
        "never overestimates, so the route found is optimal.",
        "Heuristic: Manhattan × min step cost",
    ),
    "Genetic Algorithm": (
        "Evolves a population of routes with tournament selection, crossover "
        "at shared cells and random mutation.",
        "Population 20 · 25 generations · top 25% kept",
    ),
    "Simulated Annealing": (
        "Changes one route section at a time and sometimes accepts a worse "
        "route while the temperature cools.",
        "250 iterations · temperature 2.0 → 0.05",
    ),
    "Compare All": (
        "Flies the same delivery with A*, GA and SA one after another and "
        "compares their measured results.",
        "3 sequential flights from the depot",
    ),
}

WEATHER_OPTIONS = ("Clear", "Light Rain", "Moderate Rain", "Heavy Rain")
WEATHER_LABELS = {
    "Clear": "Clear",
    "Light Rain": "Light",
    "Moderate Rain": "Moderate",
    "Heavy Rain": "Heavy",
}
DIRECTIONS = (
    "North", "North-East", "East", "South-East",
    "South", "South-West", "West", "North-West",
)
DIRECTION_VECTORS = {
    "North": (0.0, -1.0), "North-East": (0.7071, -0.7071),
    "East": (1.0, 0.0), "South-East": (0.7071, 0.7071),
    "South": (0.0, 1.0), "South-West": (-0.7071, 0.7071),
    "West": (-1.0, 0.0), "North-West": (-0.7071, -0.7071),
}
RAINFALL = {
    "Light Rain": (55, 230, 9),
    "Moderate Rain": (105, 330, 13),
    "Heavy Rain": (170, 460, 17),
}
STATUS_LABELS = {
    "idle": ("Idle", SUBTLE),
    "running": ("Running", INFO),
    "paused": ("Paused", WARNING),
    "waiting": ("Waiting", WARNING),
    "delivered": ("Delivered", SUCCESS),
    "aborted": ("Aborted", DANGER),
}


FONT_DIR = Path(__file__).resolve().parents[1] / "assets" / "fonts"
FONT_FILES = {
    "regular": "Inter-Regular.ttf",
    "medium": "Inter-Medium.ttf",
    "semibold": "Inter-SemiBold.ttf",
}


def _enable_high_dpi() -> None:
    """Render at the monitor's real resolution instead of letting Windows
    stretch a low-resolution window (which makes all text blurry)."""
    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _mix(first: tuple[int, int, int], second: tuple[int, int, int], amount: float) -> tuple[int, int, int]:
    return tuple(round(a + (b - a) * amount) for a, b in zip(first, second))


def _format_clock(seconds: float) -> str:
    seconds = max(0, int(seconds + 1e-6))  # 335.9999999 is 5:36, not 5:35.
    return f"{seconds // 60}:{seconds % 60:02d}"


def _format_ms(seconds: float) -> str:
    milliseconds = seconds * 1000
    return f"{milliseconds:.1f} ms" if milliseconds < 100 else f"{milliseconds:.0f} ms"


class DronePlannerApp:
    def __init__(self) -> None:
        _enable_high_dpi()
        pygame.init()
        pygame.display.set_caption("Smart Drone Delivery Planner")
        self.screen = pygame.display.set_mode(self._initial_window_size(), pygame.RESIZABLE)
        self.clock = pygame.time.Clock()
        self.ui_scale = 0.0
        self._update_scale()

        self.city = CityGrid()
        self.config = Configuration()
        self.obstacles = ObstacleField(self.city)
        self.simulator = MissionSimulator(self.city, self.obstacles)
        self.compare_all_running = False
        self.compare_all_index = 0
        self.compare_all_results: dict[str, PlannerComparison] = {}
        self.compare_all_paths: dict[str, tuple[Cell, ...]] = {}
        self.selection_mode: str | None = None
        self.clicked_control: str | None = None
        self.click_feedback_until = 0
        self.notice = "Choose an algorithm, then set pickup and drop-off on the map."
        self.notice_is_error = False
        self.hovered_cell: Cell | None = None
        self.settings_scroll = 0
        self.settings_content_height = 0
        self.settings_viewport = pygame.Rect(0, 0, 0, 0)
        self.hitboxes: list[tuple[str, pygame.Rect]] = []
        self.map_view_rect = pygame.Rect(0, 0, 0, 0)
        self.grid_rect = pygame.Rect(0, 0, 0, 0)
        self.map_origin: Point = (0, 0)
        self.tile_width = 1.0
        self.tile_height = 1.0
        self.active_slider: str | None = None

        # "Explain A*" step-by-step replay.
        self.explain_active = False
        self.explain_leg = 1
        self.explain_step = 0
        self.explain_playing = False
        self.explain_play_time = 0.0
        self.explain_trace: AStarTrace | None = None
        self.explain_route: RoutePlan | None = None
        self.explain_error: str | None = None
        self.explain_inputs: tuple | None = None
        self.explain_paused_mission = False
        self._explain_cache_key: tuple | None = None
        self._explain_cache: tuple = ()
        self.cell_font_size = 0
        self.cell_font: pygame.font.Font | None = None
        self.cell_font_bold: pygame.font.Font | None = None

    # ------------------------------------------------------------------
    # Sizing, fonts and text helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _initial_window_size() -> tuple[int, int]:
        desktop_sizes = pygame.display.get_desktop_sizes()
        if desktop_sizes:
            desktop_width, desktop_height = desktop_sizes[0]
        else:
            display_info = pygame.display.Info()
            desktop_width, desktop_height = display_info.current_w, display_info.current_h

        if desktop_width <= 0 or desktop_height <= 0:
            raise RuntimeError("Unable to detect the available display resolution.")
        return int(desktop_width * 0.9), int(desktop_height * 0.88)

    def _update_scale(self) -> None:
        width, height = self.screen.get_size()
        # 1.0 at 1920×1080; larger on high-resolution screens, smaller on laptops.
        scale = round(_clamp(min(width / 1920, height / 1080), 0.62, 3.0) * 50) / 50
        if scale != self.ui_scale:
            self.ui_scale = scale
            self._load_fonts()

    def _load_fonts(self) -> None:
        def font(size: int, weight: str = "regular") -> pygame.font.Font:
            pixel_size = max(10, round(size * self.ui_scale))
            path = FONT_DIR / FONT_FILES[weight]
            if path.exists():
                return pygame.font.Font(str(path), pixel_size)
            fallback = "segoeuisemibold,segoeui" if weight != "regular" else "segoeui"
            return pygame.font.SysFont(fallback, pixel_size)

        self.title_font = font(26, "semibold")
        self.h2_font = font(19, "semibold")
        self.font = font(16)
        self.strong_font = font(16, "semibold")
        self.small_font = font(15)
        self.caption_font = font(13, "medium")
        self.metric_font = font(25, "semibold")

    def px(self, value: float) -> int:
        return max(1, round(value * self.ui_scale))

    def _text(
        self, target: pygame.Surface, message: str, position: tuple[int, int],
        color: tuple[int, int, int] = TEXT, font: pygame.font.Font | None = None,
        max_width: int | None = None,
    ) -> pygame.Rect:
        selected_font = font or self.font
        rendered = selected_font.render(message, True, color)
        if max_width is not None and rendered.get_width() > max_width:
            while message and selected_font.size(message + "…")[0] > max_width:
                message = message[:-1]
            rendered = selected_font.render(message + "…", True, color)
        return target.blit(rendered, position)

    def _text_centered(
        self, message: str, center: tuple[int, int],
        color: tuple[int, int, int] = TEXT, font: pygame.font.Font | None = None,
    ) -> pygame.Rect:
        selected_font = font or self.font
        width, height = selected_font.size(message)
        return self._text(
            self.screen, message,
            (round(center[0] - width / 2), round(center[1] - height / 2)),
            color, selected_font,
        )

    def _text_right(
        self, message: str, right: int, y: int,
        color: tuple[int, int, int] = TEXT, font: pygame.font.Font | None = None,
    ) -> pygame.Rect:
        selected_font = font or self.font
        return self._text(
            self.screen, message, (right - selected_font.size(message)[0], y),
            color, selected_font,
        )

    @staticmethod
    def _wrap(message: str, font: pygame.font.Font, width: int) -> list[str]:
        lines: list[str] = []
        current = ""
        for word in message.split():
            candidate = f"{current} {word}".strip()
            if current and font.size(candidate)[0] > width:
                lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)
        return lines

    def _control_highlighted(self, key: str, rect: pygame.Rect) -> bool:
        return (
            rect.collidepoint(pygame.mouse.get_pos())
            or (
                self.clicked_control == key
                and pygame.time.get_ticks() < self.click_feedback_until
            )
        )

    def _card(
        self, rect: pygame.Rect, title: str | None = None,
        trailing: str | None = None,
    ) -> int:
        """Draw a rounded card and return the y coordinate below its title."""
        radius = self.px(10)
        pygame.draw.rect(self.screen, SURFACE, rect, border_radius=radius)
        pygame.draw.rect(self.screen, BORDER, rect, width=1, border_radius=radius)
        top = rect.y + self.px(14)
        if title is None:
            return top
        self._text(
            self.screen, title, (rect.x + self.px(16), top), TEXT,
            self.h2_font, rect.width - self.px(32),
        )
        if trailing:
            self._text_right(
                trailing, rect.right - self.px(16),
                top + (self.h2_font.get_height() - self.small_font.get_height()) // 2,
                MUTED, self.small_font,
            )
        return top + self.h2_font.get_height() + self.px(10)

    # ------------------------------------------------------------------
    # Layout and header
    # ------------------------------------------------------------------
    def _layout(self) -> dict[str, pygame.Rect]:
        width, height = self.screen.get_size()
        margin = self.px(16)
        gap = self.px(14)
        header_height = self.px(72)
        side_width = int(_clamp(width * 0.2, self.px(330), self.px(400)))
        compare_width = int(_clamp(width * 0.26, self.px(420), self.px(520)))
        map_width = max(1, width - margin * 2 - side_width - compare_width - gap * 2)
        top_y = header_height + self.px(14)
        row_height = max(1, height - top_y - margin)
        settings_rect = pygame.Rect(margin, top_y, side_width, row_height)
        map_rect = pygame.Rect(settings_rect.right + gap, top_y, map_width, row_height)
        compare_rect = pygame.Rect(map_rect.right + gap, top_y, compare_width, row_height)
        return {"settings": settings_rect, "map": map_rect, "compare": compare_rect}

    def _draw_header(self) -> None:
        width = self.screen.get_width()
        height = self.px(72)
        pygame.draw.rect(self.screen, SURFACE, (0, 0, width, height))
        pygame.draw.line(self.screen, BORDER, (0, height - 1), (width, height - 1))

        icon_center = (self.px(36), height // 2)
        self._draw_quadcopter(icon_center, DEPOT_COLOR, False, 0.0, icon_size=self.px(26))
        text_x = self.px(62)
        title_height = self.title_font.get_height()
        subtitle_height = self.small_font.get_height()
        title_y = (height - title_height - subtitle_height) // 2
        self._text(self.screen, "Smart Drone Delivery Planner", (text_x, title_y), TEXT, self.title_font)

        # Subtitle names each algorithm next to its colour swatch.
        x = text_x
        y = title_y + title_height
        self._text(self.screen, "Comparing", (x, y), MUTED, self.small_font)
        x += self.small_font.size("Comparing ")[0]
        for name in COMPARE_ALGORITHMS:
            swatch = pygame.Rect(x, y + subtitle_height // 2 - self.px(4), self.px(8), self.px(8))
            pygame.draw.rect(self.screen, ALGORITHM_COLORS[name], swatch, border_radius=self.px(2))
            x += self.px(12)
            x = self._text(self.screen, name, (x, y), MUTED, self.small_font).right + self.px(12)

        # Status pill on the right.
        indicator, color = self._algorithm_indicator()
        pill_height = self.px(34)
        text_width = self.strong_font.size(indicator)[0]
        clock_label = None
        if self.simulator.status != "idle":
            clock_label = f"Sim time {_format_clock(self.simulator.elapsed_seconds)}"
        clock_width = self.small_font.size(clock_label)[0] + self.px(28) if clock_label else 0
        pill = pygame.Rect(0, (height - pill_height) // 2, text_width + self.px(40), pill_height)
        pill.right = width - self.px(16) - clock_width
        pygame.draw.rect(self.screen, SURFACE_2, pill, border_radius=pill_height // 2)
        pygame.draw.rect(self.screen, BORDER, pill, width=1, border_radius=pill_height // 2)
        pygame.draw.circle(self.screen, color, (pill.x + self.px(16), pill.centery), self.px(5))
        self._text(
            self.screen, indicator,
            (pill.x + self.px(28), pill.centery - self.strong_font.get_height() // 2),
            TEXT, self.strong_font,
        )
        if clock_label:
            self._text_right(
                clock_label, width - self.px(16),
                pill.centery - self.small_font.get_height() // 2, MUTED, self.small_font,
            )

    def _algorithm_indicator(self) -> tuple[str, tuple[int, int, int]]:
        if self.compare_all_running:
            algorithm = COMPARE_ALGORITHMS[self.compare_all_index]
            run_state = {"paused": "PAUSED", "waiting": "WAITING"}.get(
                self.simulator.status, "RUN"
            )
            return (
                f"{run_state} {self.compare_all_index + 1}/3 • {algorithm}",
                ALGORITHM_COLORS[algorithm],
            )
        if len(self.compare_all_results) == len(COMPARE_ALGORITHMS):
            return "COMPARE ALL COMPLETE", SUCCESS
        if self.simulator.is_active:
            algorithm = self._flying_algorithm()
            run_state = {"paused": "PAUSED", "waiting": "WAITING"}.get(
                self.simulator.status, "RUNNING"
            )
            return f"{run_state} • {algorithm}", ALGORITHM_COLORS[algorithm]
        return f"READY • {self.config.algorithm}", ALGORITHM_COLORS[self.config.algorithm]

    def _flying_algorithm(self) -> str:
        algorithm = self.simulator.params.algorithm
        return "A* Search" if algorithm == "Compare All" else algorithm

    # ------------------------------------------------------------------
    # Left panel: mission setup
    # ------------------------------------------------------------------
    def _draw_settings(self, rect: pygame.Rect) -> None:
        self._card(rect)
        px = self.px
        viewport = pygame.Rect(rect.x + px(6), rect.y + px(6), rect.width - px(12), rect.height - px(12))
        self.hitboxes = []
        parent_clip = self.screen.get_clip()
        self.screen.set_clip(viewport.clip(parent_clip) if parent_clip else viewport)
        x = viewport.x + px(12)
        width = viewport.width - px(24)
        y = viewport.y + px(12) - self.settings_scroll
        content_top = y
        active = self.simulator.is_active
        column_gap = px(8)
        column_width = (width - column_gap) // 2

        def section(number: int, label: str, locked: bool = False) -> None:
            nonlocal y
            radius = px(10)
            center = (x + radius, y + radius)
            pygame.draw.circle(self.screen, SURFACE_3, center, radius)
            self._text_centered(str(number), center, TEXT, self.caption_font)
            self._text(
                self.screen, label.upper(),
                (x + radius * 2 + px(8), center[1] - self.caption_font.get_height() // 2),
                MUTED, self.caption_font,
            )
            if locked:
                self._text_right(
                    "LOCKED IN FLIGHT", x + width,
                    center[1] - self.caption_font.get_height() // 2,
                    WARNING, self.caption_font,
                )
            y += radius * 2 + px(10)

        def button_fill(key: str, button: pygame.Rect, enabled: bool, selected: bool) -> tuple[int, int, int]:
            if selected:
                return SURFACE_3
            if enabled and self._control_highlighted(key, button):
                return _mix(SURFACE_2, SURFACE_3, 0.7)
            return SURFACE_2

        # 1. Algorithm ------------------------------------------------------
        section(1, "Algorithm", locked=active)
        button_height = px(40)
        for index, name in enumerate(ALGORITHMS):
            button = pygame.Rect(
                x + (index % 2) * (column_width + column_gap),
                y + (index // 2) * (button_height + column_gap),
                column_width, button_height,
            )
            key = f"algo:{name}"
            selected = self.config.algorithm == name
            enabled = not active
            color = ALGORITHM_COLORS[name]
            pygame.draw.rect(
                self.screen, button_fill(key, button, enabled, selected),
                button, border_radius=px(8),
            )
            pygame.draw.rect(
                self.screen, color if selected else BORDER, button,
                width=2 if selected else 1, border_radius=px(8),
            )
            pygame.draw.circle(self.screen, color, (button.x + px(16), button.centery), px(5))
            label_font = self.strong_font if selected else self.font
            self._text(
                self.screen, BUTTON_NAMES[name],
                (button.x + px(28), button.centery - label_font.get_height() // 2),
                TEXT if selected else (MUTED if enabled else SUBTLE),
                label_font, button.width - px(34),
            )
            if enabled:
                self.hitboxes.append((key, button))
        y += button_height * 2 + column_gap + px(10)

        description, parameters = ALGORITHM_INFO[self.config.algorithm]
        lines = self._wrap(description, self.small_font, width - px(24))
        line_height = self.small_font.get_linesize()
        info_height = px(10) + len(lines) * line_height + px(6) + self.caption_font.get_height() + px(10)
        info = pygame.Rect(x, y, width, info_height)
        pygame.draw.rect(self.screen, SURFACE_2, info, border_radius=px(8))
        pygame.draw.rect(
            self.screen, ALGORITHM_COLORS[self.config.algorithm],
            pygame.Rect(info.x, info.y + px(8), px(3), info.height - px(16)),
            border_radius=px(2),
        )
        text_y = info.y + px(10)
        for line in lines:
            self._text(self.screen, line, (info.x + px(14), text_y), MUTED, self.small_font)
            text_y += line_height
        self._text(
            self.screen, parameters, (info.x + px(14), text_y + px(6)),
            TEXT, self.caption_font, info.width - px(24),
        )
        y += info_height + px(18)

        # 2. Mission --------------------------------------------------------
        section(2, "Mission", locked=active)
        location_height = px(52)
        for index, (key, label, cell, color, mode) in enumerate((
            ("set_pickup", "PICKUP", self.config.pickup, PICKUP_COLOR, "pickup"),
            ("set_dropoff", "DROP-OFF", self.config.dropoff, DROPOFF_COLOR, "dropoff"),
        )):
            button = pygame.Rect(
                x + index * (column_width + column_gap), y, column_width, location_height,
            )
            choosing = self.selection_mode == mode
            enabled = not active
            pygame.draw.rect(
                self.screen, button_fill(key, button, enabled, choosing),
                button, border_radius=px(8),
            )
            pygame.draw.rect(
                self.screen, color if choosing else BORDER, button,
                width=2 if choosing else 1, border_radius=px(8),
            )
            pygame.draw.circle(
                self.screen, color, (button.x + px(14), button.y + px(15)), px(4),
            )
            self._text(
                self.screen, label, (button.x + px(24), button.y + px(8)),
                color, self.caption_font,
            )
            if choosing:
                value, value_color = "Click the map…", TEXT
            elif cell is None:
                value, value_color = "Click to set", SUBTLE
            else:
                value, value_color = f"Cell ({cell[0]}, {cell[1]})", TEXT
            self._text(
                self.screen, value, (button.x + px(12), button.y + px(26)),
                value_color, self.strong_font if cell else self.font,
                button.width - px(20),
            )
            if enabled:
                self.hitboxes.append((key, button))
        y += location_height + px(14)

        def slider(
            key: str, label: str, value_label: str, value: float,
            low: float, high: float, enabled: bool,
            value_color: tuple[int, int, int] = TEXT, note: str | None = None,
        ) -> None:
            nonlocal y
            self._text(self.screen, label, (x, y), MUTED, self.small_font)
            self._text_right(
                value_label, x + width,
                y + self.small_font.get_height() - self.strong_font.get_height(),
                value_color if enabled else SUBTLE, self.strong_font,
            )
            track_y = y + self.small_font.get_height() + px(10)
            track = pygame.Rect(x + px(2), track_y, width - px(4), px(6))
            hit = track.inflate(0, px(22))
            highlighted = enabled and self._control_highlighted(key, hit)
            pygame.draw.rect(
                self.screen, SURFACE_3 if highlighted else SURFACE_2, track,
                border_radius=px(3),
            )
            ratio = _clamp((value - low) / (high - low), 0, 1)
            fill_color = value_color if value_color != TEXT else (176, 190, 210)
            if not enabled:
                fill_color = SUBTLE
            filled = pygame.Rect(track.x, track.y, max(px(6), int(track.width * ratio)), track.height)
            pygame.draw.rect(self.screen, fill_color, filled, border_radius=px(3))
            knob = (int(track.x + track.width * ratio), track.centery)
            pygame.draw.circle(self.screen, TEXT if enabled else MUTED, knob, px(8))
            pygame.draw.circle(self.screen, fill_color, knob, px(8), width=px(2))
            if enabled:
                self.hitboxes.append((key, hit))
            y = track.bottom + px(12)
            if note:
                self._text(self.screen, note, (x, y - px(4)), value_color, self.small_font, width)
                y += self.small_font.get_height() + px(4)

        overweight = self.config.package_weight > MAX_PACKAGE_WEIGHT_KG
        slider(
            "weight", "Package weight", f"{self.config.package_weight:.1f} kg",
            self.config.package_weight, 0.5, 8.0, not active,
            DANGER if overweight else TEXT,
            f"Over the {MAX_PACKAGE_WEIGHT_KG:.0f} kg drone limit" if overweight else None,
        )
        slider(
            "battery", "Battery capacity", f"{self.config.battery_capacity}%",
            self.config.battery_capacity, 20, 100, not active,
        )
        y += px(8)

        # 3. Conditions -----------------------------------------------------
        section(3, "Conditions")
        self._text(self.screen, "Weather", (x, y), MUTED, self.small_font)
        y += self.small_font.get_height() + px(6)
        segment_gap = px(4)
        segment_width = (width - segment_gap * 3) // 4
        segment_height = px(32)
        for index, weather in enumerate(WEATHER_OPTIONS):
            segment = pygame.Rect(
                x + index * (segment_width + segment_gap), y, segment_width, segment_height,
            )
            key = f"weather:{weather}"
            selected = self.config.weather == weather
            pygame.draw.rect(
                self.screen, button_fill(key, segment, True, selected),
                segment, border_radius=px(6),
            )
            outline = (DANGER if weather == "Heavy Rain" else TEXT) if selected else BORDER
            pygame.draw.rect(
                self.screen, outline, segment, width=2 if selected else 1,
                border_radius=px(6),
            )
            self._text_centered(
                WEATHER_LABELS[weather], segment.center,
                TEXT if selected else MUTED,
                self.strong_font if selected else self.small_font,
            )
            self.hitboxes.append((key, segment))
        y += segment_height + px(6)
        if self.config.weather == "Heavy Rain":
            self._text(self.screen, "Heavy rain grounds the drone", (x, y), DANGER, self.small_font, width)
            y += self.small_font.get_height() + px(4)
        y += px(8)

        slider(
            "wind_speed", "Wind speed", f"{self.config.wind_speed} km/h",
            self.config.wind_speed, 0, 60, True,
        )

        # Wind direction stepper with an arrow showing where the wind blows.
        row_height = px(34)
        self._text(
            self.screen, "Wind direction",
            (x, y + (row_height - self.small_font.get_height()) // 2), MUTED, self.small_font,
        )
        stepper = pygame.Rect(0, y, int(width * 0.6), row_height)
        stepper.right = x + width
        pygame.draw.rect(self.screen, SURFACE_2, stepper, border_radius=px(6))
        pygame.draw.rect(self.screen, BORDER, stepper, width=1, border_radius=px(6))
        for key, side in (("wind_prev", -1), ("wind_next", 1)):
            arrow_box = pygame.Rect(0, stepper.y, row_height, row_height)
            if side < 0:
                arrow_box.left = stepper.left
            else:
                arrow_box.right = stepper.right
            if self._control_highlighted(key, arrow_box):
                pygame.draw.rect(self.screen, SURFACE_3, arrow_box, border_radius=px(6))
            cx, cy = arrow_box.center
            size = px(5)
            pygame.draw.polygon(self.screen, TEXT, (
                (cx + side * size, cy), (cx - side * size, cy - size), (cx - side * size, cy + size),
            ))
            self.hitboxes.append((key, arrow_box))
        direction = self.config.wind_direction
        vector = DIRECTION_VECTORS[direction]
        label_width = self.small_font.size(direction)[0]
        arrow_length = px(8)
        content_width = arrow_length * 2 + px(8) + label_width
        cx = stepper.centerx - content_width // 2 + arrow_length
        cy = stepper.centery
        tip = (cx + vector[0] * arrow_length, cy + vector[1] * arrow_length)
        tail = (cx - vector[0] * arrow_length, cy - vector[1] * arrow_length)
        pygame.draw.line(self.screen, INFO, tail, tip, px(2))
        pygame.draw.circle(self.screen, INFO, (round(tip[0]), round(tip[1])), px(3))
        self._text(
            self.screen, direction,
            (cx + arrow_length + px(8), cy - self.small_font.get_height() // 2),
            TEXT, self.small_font,
        )
        y += row_height + px(18)

        # 4. Dynamic obstacles ---------------------------------------------
        section(4, "Dynamic obstacles")
        switch_height = px(38)
        for index, (key, label, enabled) in enumerate((
            ("birds", "Birds", self.config.moving_birds),
            ("other_drones", "Other drones", self.config.other_drones),
        )):
            row = pygame.Rect(x + index * (column_width + column_gap), y, column_width, switch_height)
            pygame.draw.rect(
                self.screen, button_fill(key, row, True, False), row, border_radius=px(8),
            )
            pygame.draw.rect(
                self.screen, SUCCESS if enabled else BORDER, row, width=1, border_radius=px(8),
            )
            self._text(
                self.screen, label,
                (row.x + px(10), row.centery - self.small_font.get_height() // 2),
                TEXT if enabled else MUTED, self.small_font, row.width - px(56),
            )
            track = pygame.Rect(0, 0, px(32), px(18))
            track.midright = (row.right - px(10), row.centery)
            pygame.draw.rect(
                self.screen, SUCCESS if enabled else SURFACE_3, track, border_radius=track.height // 2,
            )
            knob_x = track.right - track.height // 2 if enabled else track.x + track.height // 2
            pygame.draw.circle(self.screen, TEXT, (knob_x, track.centery), track.height // 2 - px(3))
            self.hitboxes.append((key, row))
        y += switch_height + px(18)

        # 5. Run ------------------------------------------------------------
        section(5, "Run")
        status = self.simulator.status
        if status in ("running", "waiting"):
            primary = ("pause", "Pause", WARNING)
        elif status == "paused":
            primary = ("resume", "Resume", SUCCESS)
        else:
            primary = ("start", "Start mission", DEPOT_COLOR)
        key, label, color = primary
        primary_button = pygame.Rect(x, y, width, px(46))
        highlighted = self._control_highlighted(key, primary_button)
        pygame.draw.rect(
            self.screen, _mix(color, (255, 255, 255), 0.18) if highlighted else color,
            primary_button, border_radius=px(8),
        )
        if key == "start":
            # A small "play" triangle helps the main action stand out.
            cx = primary_button.centerx - self.h2_font.size(label)[0] // 2 - px(18)
            cy = primary_button.centery
            pygame.draw.polygon(self.screen, BG, (
                (cx - px(5), cy - px(7)), (cx - px(5), cy + px(7)), (cx + px(7), cy),
            ))
        self._text_centered(label, primary_button.center, BG, self.h2_font)
        self.hitboxes.append((key, primary_button))
        y += primary_button.height + px(8)

        for index, (key, label, enabled) in enumerate((
            ("reset_sim", "Reset run", status != "idle"),
            ("reset", "Reset all", True),
        )):
            button = pygame.Rect(x + index * (column_width + column_gap), y, column_width, px(36))
            pygame.draw.rect(
                self.screen, button_fill(key, button, enabled, False), button, border_radius=px(8),
            )
            pygame.draw.rect(self.screen, BORDER, button, width=1, border_radius=px(8))
            self._text_centered(
                label, button.center, TEXT if enabled else SUBTLE, self.font,
            )
            if enabled:
                self.hitboxes.append((key, button))
        y += px(36) + px(12)

        # Credits: pinned to the bottom of the panel when there is room,
        # otherwise placed after the controls (reachable by scrolling).
        name_lines: list[str] = []
        for name in DEVELOPERS:
            candidate = f"{name_lines[-1]}  ·  {name}" if name_lines else name
            if name_lines and self.small_font.size(candidate)[0] <= width:
                name_lines[-1] = candidate
            else:
                name_lines.append(name)
        line_height = self.small_font.get_linesize()
        credits_height = (
            px(14) + self.caption_font.get_height() + px(6) + line_height * len(name_lines)
        )
        bottom_anchor = viewport.bottom - px(12) - credits_height - self.settings_scroll
        credits_top = max(y + px(6), bottom_anchor)
        pygame.draw.line(
            self.screen, BORDER, (x, credits_top), (x + width, credits_top),
        )
        label_y = credits_top + px(14)
        self._text(self.screen, "DEVELOPED BY", (x, label_y), SUBTLE, self.caption_font)
        names_y = label_y + self.caption_font.get_height() + px(6)
        for line in name_lines:
            self._text(self.screen, line, (x, names_y), MUTED, self.small_font, width)
            names_y += line_height
        y = credits_top + credits_height + px(12)

        self.settings_content_height = max(0, y - content_top)
        max_scroll = max(0, self.settings_content_height - viewport.height)
        self.settings_scroll = int(_clamp(self.settings_scroll, 0, max_scroll))
        self.screen.set_clip(parent_clip)
        self.settings_viewport = viewport
        self.hitboxes = [
            (key, hit_rect.clip(viewport)) for key, hit_rect in self.hitboxes
            if hit_rect.colliderect(viewport)
        ]
        if max_scroll:
            track = pygame.Rect(rect.right - px(7), viewport.y + px(6), px(3), viewport.height - px(12))
            pygame.draw.rect(self.screen, SURFACE_2, track, border_radius=px(2))
            thumb_height = max(px(28), int(track.height * viewport.height / self.settings_content_height))
            thumb_y = track.y + int((track.height - thumb_height) * self.settings_scroll / max_scroll)
            pygame.draw.rect(
                self.screen, SUBTLE, pygame.Rect(track.x, thumb_y, track.width, thumb_height),
                border_radius=px(2),
            )

    # ------------------------------------------------------------------
    # Centre panel: city map
    # ------------------------------------------------------------------
    def _draw_map(self, rect: pygame.Rect) -> None:
        px = self.px
        content_top = self._card(rect, "City map")
        self._draw_map_header_controls(rect)
        status_height = px(42)
        legend_rows = 1 + max(
            (row for _, row, _ in self._legend_layout(rect.width - px(32))), default=0,
        )
        legend_height = legend_rows * self._legend_row_height()
        status_bar = pygame.Rect(
            rect.x + px(14), rect.bottom - px(14) - status_height,
            rect.width - px(28), status_height,
        )
        legend_rect = pygame.Rect(
            rect.x + px(16), status_bar.y - px(8) - legend_height,
            rect.width - px(32), legend_height,
        )
        map_area = pygame.Rect(
            rect.x + px(14), content_top,
            rect.width - px(28), max(1, legend_rect.y - px(8) - content_top),
        )
        self.map_view_rect = map_area

        tile = max(1, int(min(map_area.width / self.city.columns, map_area.height / self.city.rows)))
        self.tile_width = self.tile_height = float(tile)
        grid = pygame.Rect(0, 0, tile * self.city.columns, tile * self.city.rows)
        grid.center = map_area.center
        self.grid_rect = grid
        self.map_origin = (grid.x + tile / 2, grid.y + tile / 2)

        parent_clip = self.screen.get_clip()
        self.screen.set_clip(map_area.clip(parent_clip) if parent_clip else map_area)
        self._draw_ground()
        overlay = pygame.Surface(grid.size, pygame.SRCALPHA)
        if not self.explain_active:
            self._draw_explored_cells(overlay)
            self._draw_safety_buffers(overlay)
        self._draw_restricted_zones(overlay)
        self.screen.blit(overlay, grid.topleft)
        for building in self.city.buildings:
            self._draw_building(building)
        self._draw_restricted_zone_labels()
        if self.explain_active:
            self._draw_explain_overlay()
        else:
            self._draw_ghost_routes()
            self._draw_route()
            self._draw_birds()
            self._draw_other_drones()
        self._draw_location_marker(self.simulator.start_cell, "DEPOT", DEPOT_COLOR)
        self._draw_location_marker(self.config.pickup, "PICKUP", PICKUP_COLOR)
        self._draw_location_marker(self.config.dropoff, "DROP-OFF", DROPOFF_COLOR)
        if not self.explain_active:
            self._draw_delivery_drone()
            self._draw_weather()
        self._draw_hover()
        self.screen.set_clip(parent_clip)

        self._draw_legend(legend_rect)
        self._draw_status_bar(status_bar)

    def _draw_map_header_controls(self, rect: pygame.Rect) -> None:
        """Explain-A* and Shuffle-map buttons, plus map facts, beside the title."""
        px = self.px
        title_center_y = rect.y + px(14) + self.h2_font.get_height() // 2
        icon_width = px(18)
        button_height = self.h2_font.get_height() + px(10)

        def header_button(key: str, label: str, right: int, enabled: bool, selected: bool, icon) -> pygame.Rect:
            button = pygame.Rect(0, 0, self.font.size(label)[0] + icon_width + px(30), button_height)
            button.midright = (right, title_center_y)
            highlighted = enabled and self._control_highlighted(key, button)
            fill = SURFACE_3 if highlighted or selected else SURFACE_2
            pygame.draw.rect(self.screen, fill, button, border_radius=px(8))
            pygame.draw.rect(
                self.screen, ASTAR_COLOR if selected else BORDER, button,
                width=2 if selected else 1, border_radius=px(8),
            )
            color = TEXT if enabled else SUBTLE
            icon((button.x + px(12) + icon_width // 2, button.centery), icon_width, color)
            self._text(
                self.screen, label,
                (button.x + px(18) + icon_width, button.centery - self.font.get_height() // 2),
                color, self.font,
            )
            if enabled:
                self.hitboxes.append((key, button))
            return button

        shuffle = header_button(
            "shuffle_map", "Shuffle map", rect.right - px(14),
            not self.simulator.is_active, False, self._draw_shuffle_icon,
        )
        explain = header_button(
            "explain", "Exit explain" if self.explain_active else "Explain A*",
            shuffle.x - px(8), True, self.explain_active, self._draw_explain_icon,
        )

        layout = "Original layout" if self.city.seed is None else f"Layout #{self.city.seed}"
        facts = f"{layout} · 1 cell = 100 m"
        button = explain
        title_right = rect.x + px(16) + self.h2_font.size("City map")[0] + px(16)
        available = button.x - px(14) - title_right
        if available > px(60):
            width = min(self.small_font.size(facts)[0], available)
            self._text(
                self.screen, facts,
                (button.x - px(14) - width, title_center_y - self.small_font.get_height() // 2),
                MUTED, self.small_font, available,
            )

    def _draw_explain_icon(self, center: tuple[int, int], size: int, color: tuple[int, int, int]) -> None:
        """Three connected nodes: a tiny search tree."""
        cx, cy = center
        half = size // 2
        radius = max(2, size // 7)
        points = ((cx - half + radius, cy + half // 2), (cx, cy - half // 2), (cx + half - radius, cy + half // 2))
        pygame.draw.line(self.screen, color, points[0], points[1], max(1, self.px(2)))
        pygame.draw.line(self.screen, color, points[1], points[2], max(1, self.px(2)))
        for point in points:
            pygame.draw.circle(self.screen, color, point, radius)

    def _draw_shuffle_icon(self, center: tuple[int, int], size: int, color: tuple[int, int, int]) -> None:
        """Two crossing arrows, the usual 'shuffle' symbol."""
        cx, cy = center
        half = size // 2
        gap = max(2, size // 4)
        thickness = max(1, self.px(2))
        head = max(2, size // 5)
        for start_y, end_y in ((cy - gap, cy + gap), (cy + gap, cy - gap)):
            start = (cx - half, start_y)
            end = (cx + half - head, end_y)
            pygame.draw.line(self.screen, color, start, end, thickness)
            tip = (cx + half, end_y)
            pygame.draw.polygon(self.screen, color, (
                tip, (tip[0] - head, end_y - head), (tip[0] - head, end_y + head),
            ))

    def _shuffle_map(self, seed: int | None = None) -> None:
        """Replace the city with a new random layout and reset the run."""
        if seed is None:
            previous = self.city.seed
            seed = previous
            while seed == previous:
                seed = random.randint(1000, 9999)
        self._set_city(CityGrid(seed))
        cleared = []
        for label, attribute in (("pickup", "pickup"), ("drop-off", "dropoff")):
            cell = getattr(self.config, attribute)
            if cell is not None and self.city.location_error(cell):
                setattr(self.config, attribute, None)
                cleared.append(label)
        self.notice = f"Map shuffled: layout #{self.city.seed}."
        if cleared:
            self.notice += f" The {' and '.join(cleared)} landed on a blocked cell; set it again."
        self.notice_is_error = False

    def _set_city(self, city: CityGrid) -> None:
        self._clear_compare_all()
        self.selection_mode = None
        self.hovered_cell = None
        self.city = city
        self.obstacles = ObstacleField(city)
        self.simulator = MissionSimulator(city, self.obstacles)

    def _project_position(self, position: tuple[float, float]) -> Point:
        return project_grid_cell(position, self.map_origin, self.tile_width, self.tile_height)

    def _project_vertex(self, col: float, row: float) -> Point:
        return project_grid_vertex(col, row, self.map_origin, self.tile_width, self.tile_height)

    def _cell_rect(self, cell: Cell) -> pygame.Rect:
        tile = int(self.tile_width)
        return pygame.Rect(
            self.grid_rect.x + cell[0] * tile, self.grid_rect.y + cell[1] * tile, tile, tile,
        )

    def _draw_ground(self) -> None:
        tile = int(self.tile_width)
        pygame.draw.rect(self.screen, MAP_GROUND, self.grid_rect)
        for row in range(self.city.rows):
            for col in range(self.city.columns):
                if self.city.is_road((col, row)):
                    pygame.draw.rect(self.screen, MAP_ROAD, self._cell_rect((col, row)))
        for col in range(self.city.columns + 1):
            x = self.grid_rect.x + col * tile
            pygame.draw.line(self.screen, MAP_GRID_LINE, (x, self.grid_rect.top), (x, self.grid_rect.bottom - 1))
        for row in range(self.city.rows + 1):
            y = self.grid_rect.y + row * tile
            pygame.draw.line(self.screen, MAP_GRID_LINE, (self.grid_rect.left, y), (self.grid_rect.right - 1, y))
        pygame.draw.rect(self.screen, BORDER, self.grid_rect, width=1)

    def _local_cell_rect(self, cell: Cell) -> pygame.Rect:
        rect = self._cell_rect(cell)
        rect.move_ip(-self.grid_rect.x, -self.grid_rect.y)
        return rect

    def _show_explored_cells(self) -> bool:
        return (
            self.simulator.status != "idle"
            and self._flying_algorithm() == "A* Search"
            and bool(self.simulator.explored_cells)
        )

    def _draw_explored_cells(self, overlay: pygame.Surface) -> None:
        if not self._show_explored_cells():
            return
        for cell in self.simulator.explored_cells:
            rect = self._local_cell_rect(cell).inflate(-2, -2)
            pygame.draw.rect(overlay, (*ASTAR_COLOR, 62), rect)

    def _draw_safety_buffers(self, overlay: pygame.Surface) -> None:
        if not (self.config.moving_birds or self.config.other_drones):
            return
        unsafe = self.obstacles.unsafe_cells_at(
            self._obstacle_display_time(), self.config.moving_birds, self.config.other_drones,
        )
        for cell in unsafe:
            if self.city.is_walkable(cell):
                pygame.draw.rect(overlay, (*NO_FLY_COLOR, 42), self._local_cell_rect(cell))

    def _draw_restricted_zones(self, overlay: pygame.Surface) -> None:
        for zone in self.city.restricted_zones:
            cell_rects = [self._local_cell_rect(cell) for cell in zone.cells()]
            zone_rect = cell_rects[0].unionall(cell_rects[1:])
            pygame.draw.rect(overlay, (*NO_FLY_COLOR, 70), zone_rect)
            spacing = max(6, self.px(12))
            hatch = pygame.Surface(zone_rect.size, pygame.SRCALPHA)
            for offset in range(-zone_rect.height, zone_rect.width, spacing):
                pygame.draw.line(
                    hatch, (*NO_FLY_COLOR, 120),
                    (offset, zone_rect.height), (offset + zone_rect.height, 0), max(1, self.px(2)),
                )
            overlay.blit(hatch, zone_rect.topleft)
            pygame.draw.rect(overlay, (*NO_FLY_COLOR, 230), zone_rect, width=max(1, self.px(2)))

    def _draw_restricted_zone_labels(self) -> None:
        for zone in self.city.restricted_zones:
            zone_rect = self._cell_rect((zone.col, zone.row)).union(
                self._cell_rect((zone.col + zone.width - 1, zone.row + zone.depth - 1))
            )
            label = "NO-FLY"
            width = self.caption_font.size(label)[0] + self.px(12)
            pill = pygame.Rect(0, 0, width, self.caption_font.get_height() + self.px(4))
            pill.center = zone_rect.center
            pygame.draw.rect(self.screen, (110, 30, 36), pill, border_radius=self.px(4))
            self._text_centered(label, pill.center, (255, 228, 228), self.caption_font)

    def _draw_building(self, building: Building) -> None:
        top_left = self._cell_rect((building.col, building.row))
        bottom_right = self._cell_rect(
            (building.col + building.width - 1, building.row + building.depth - 1)
        )
        footprint = top_left.union(bottom_right).inflate(-self.px(6), -self.px(6))
        height_ratio = _clamp((building.height - 25) / 55, 0, 1)
        roof = _mix((70, 85, 107), (112, 128, 153), height_ratio)
        shadow = footprint.move(self.px(4), self.px(4))
        pygame.draw.rect(self.screen, (20, 27, 38), shadow, border_radius=self.px(5))
        pygame.draw.rect(self.screen, roof, footprint, border_radius=self.px(5))
        pygame.draw.rect(
            self.screen, _mix(roof, (255, 255, 255), 0.18), footprint,
            width=1, border_radius=self.px(5),
        )
        inset = footprint.inflate(-self.px(12), -self.px(12))
        if inset.width > 4 and inset.height > 4:
            pygame.draw.rect(
                self.screen, _mix(roof, (255, 255, 255), 0.08), inset,
                width=1, border_radius=self.px(3),
            )

    def _route_points(self, cells: list[tuple[float, float]] | tuple[Cell, ...], offset: float = 0.0) -> list[tuple[int, int]]:
        points = []
        for cell in cells:
            x, y = self._project_position(cell)
            points.append((round(x + offset), round(y + offset)))
        return points

    def _draw_dashed_line(
        self, color: tuple[int, int, int], points: list[tuple[int, int]],
        width: int, dash: int, gap: int,
    ) -> None:
        carry = 0.0
        drawing = True
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            length = max(1e-6, ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)
            position = 0.0
            while position < length:
                segment = (dash if drawing else gap) - carry
                end = min(length, position + segment)
                if drawing:
                    start_point = (x1 + (x2 - x1) * position / length, y1 + (y2 - y1) * position / length)
                    end_point = (x1 + (x2 - x1) * end / length, y1 + (y2 - y1) * end / length)
                    pygame.draw.line(self.screen, color, start_point, end_point, width)
                if end - position < segment:
                    carry += end - position
                    break
                carry = 0.0
                drawing = not drawing
                position = end

    def _draw_ghost_routes(self) -> None:
        """Keep each finished Compare All route on the map for side-by-side review."""
        if not self.compare_all_paths:
            return
        current = COMPARE_ALGORITHMS[self.compare_all_index] if self.compare_all_running else None
        surface = pygame.Surface(self.screen.get_size(), pygame.SRCALPHA)
        for index, algorithm in enumerate(COMPARE_ALGORITHMS):
            path = self.compare_all_paths.get(algorithm)
            if not path or len(path) < 2 or algorithm == current:
                continue
            # Offset each route slightly so overlapping routes stay visible.
            offset = (index - 1) * self.px(5)
            points = self._route_points(path, offset)
            pygame.draw.lines(surface, (*ALGORITHM_COLORS[algorithm], 235), False, points, self.px(4))
        self.screen.blit(surface, (0, 0))

    def _compare_all_finished(self) -> bool:
        return bool(self.compare_all_paths) and not self.compare_all_running

    def _draw_route(self) -> None:
        if self.simulator.status == "idle" or self._compare_all_finished():
            return
        color = ALGORITHM_COLORS[self._flying_algorithm()]
        width = self.px(5)
        flown = list(self.simulator.traveled_cells) + [self.simulator.position]
        flown_points = self._route_points(flown)
        if len(flown_points) > 1:
            pygame.draw.lines(self.screen, BG, False, flown_points, width + self.px(4))
            pygame.draw.lines(self.screen, color, False, flown_points, width)
        if self.simulator.path:
            planned = [self.simulator.position] + list(
                self.simulator.path[self.simulator.path_index + 1:]
            )
            planned_points = self._route_points(planned)
            if len(planned_points) > 1:
                self._draw_dashed_line(
                    color, planned_points, self.px(3), self.px(10), self.px(7),
                )

    def _obstacle_display_time(self) -> float:
        if self.simulator.status == "idle":
            return pygame.time.get_ticks() / 1000 * 30
        return self.simulator.elapsed_seconds

    def _draw_other_drones(self) -> None:
        if not self.config.other_drones:
            return
        for obstacle in self.obstacles.obstacles_at(
            self._obstacle_display_time(), self.config.moving_birds, self.config.other_drones,
        ):
            if obstacle.kind == "drone":
                self._draw_quadcopter(
                    self._project_position(obstacle.position), OBSTACLE_COLOR, False, 0.75,
                )

    def _draw_quadcopter(
        self,
        center: Point,
        color: tuple[int, int, int],
        carries_parcel: bool,
        size_factor: float = 1.0,
        icon_size: int | None = None,
    ) -> None:
        size = icon_size if icon_size is not None else self.tile_width * 0.62 * size_factor
        x, y = round(center[0]), round(center[1])
        arm = max(4, round(size * 0.36))
        rotor = max(3, round(size * 0.17))
        body = max(3, round(size * 0.16))
        dark = (18, 25, 36)
        for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            end = (x + dx * arm, y + dy * arm)
            pygame.draw.line(self.screen, dark, (x, y), end, max(3, round(size * 0.1)))
            pygame.draw.line(self.screen, color, (x, y), end, max(1, round(size * 0.05)))
            pygame.draw.circle(self.screen, dark, end, rotor + 1)
            pygame.draw.circle(self.screen, color, end, rotor, width=max(1, round(size * 0.05)))
        pygame.draw.circle(self.screen, dark, (x, y), body + 2)
        pygame.draw.circle(self.screen, color, (x, y), body)
        if carries_parcel:
            parcel = max(5, round(size * 0.3))
            box = pygame.Rect(x - parcel // 2, y + body + 2, parcel, parcel)
            pygame.draw.rect(self.screen, (222, 184, 128), box, border_radius=2)
            pygame.draw.rect(self.screen, dark, box, width=1, border_radius=2)

    def _draw_delivery_drone(self) -> None:
        if self.simulator.status == "idle" and not self.compare_all_results:
            color = ALGORITHM_COLORS.get(self.config.algorithm, DEPOT_COLOR)
        else:
            color = ALGORITHM_COLORS[self._flying_algorithm()]
        if self.config.algorithm == "Compare All" and self.simulator.status == "idle":
            color = DEPOT_COLOR
        self._draw_quadcopter(
            self._project_position(self.simulator.position), color, self.simulator.carries_parcel,
        )

    def _draw_birds(self) -> None:
        if not self.config.moving_birds:
            return
        seconds = pygame.time.get_ticks() / 1000
        scale = self.tile_width / 48
        for index, obstacle in enumerate(self.obstacles.obstacles_at(
            self._obstacle_display_time(), self.config.moving_birds, self.config.other_drones,
        )):
            if obstacle.kind != "bird":
                continue
            ground = self._project_position(obstacle.position)
            x = ground[0]
            y = ground[1] + 3 * sin(seconds * 2.4 + index)
            flap = 5 * scale * sin(seconds * 9 + index * 2)
            wing = 15 * scale
            width = max(2, round(3 * scale))
            for side in (-1, 1):
                pygame.draw.lines(
                    self.screen, OBSTACLE_COLOR, False,
                    ((x, y), (x + side * wing * 0.55, y - 6 * scale - flap),
                     (x + side * wing, y - 2 * scale - flap)),
                    width,
                )

    def _draw_weather(self) -> None:
        rainfall = RAINFALL.get(self.config.weather)
        if rainfall is None:
            return
        area = self.grid_rect
        seconds = pygame.time.get_ticks() / 1000
        count, fall_speed, drop_length = rainfall
        layer = pygame.Surface(area.size, pygame.SRCALPHA)
        if self.config.weather == "Heavy Rain":
            layer.fill((15, 21, 31, 70))
        for index in range(count):
            x = (index * 47 + int(seconds * fall_speed * 0.18)) % max(1, area.width)
            y = (index * 71 + int(seconds * fall_speed)) % max(1, area.height)
            pygame.draw.line(layer, (160, 200, 235, 120), (x, y), (x - 2, y + drop_length), 1)
        self.screen.blit(layer, area.topleft)

    def _draw_location_marker(self, cell: Cell | None, label: str, color: tuple[int, int, int]) -> None:
        if cell is None:
            return
        cell_rect = self._cell_rect(cell)
        pygame.draw.rect(self.screen, color, cell_rect.inflate(-2, -2), width=max(2, self.px(2)), border_radius=self.px(4))
        radius = max(8, round(self.tile_width * 0.2))
        badge_center = (cell_rect.right - radius + self.px(2), cell_rect.y + radius - self.px(2))
        pygame.draw.circle(self.screen, BG, badge_center, radius + 2)
        pygame.draw.circle(self.screen, color, badge_center, radius)
        letter = {"PICKUP": "P", "DROP-OFF": "D", "DEPOT": "H"}[label]
        self._text_centered(letter, badge_center, BG, self.caption_font)
        if self.explain_active:
            return  # name tags would cover the numbers in neighbouring cells

        tag_width = self.caption_font.size(label)[0] + self.px(12)
        tag_height = self.caption_font.get_height() + self.px(4)
        tag = pygame.Rect(0, 0, tag_width, tag_height)
        tag.midbottom = (cell_rect.centerx, cell_rect.top - self.px(3))
        if tag.top < self.grid_rect.top:
            tag.midtop = (cell_rect.centerx, cell_rect.bottom + self.px(3))
        tag.clamp_ip(self.grid_rect)
        pygame.draw.rect(self.screen, BG, tag, border_radius=self.px(4))
        pygame.draw.rect(self.screen, color, tag, width=1, border_radius=self.px(4))
        self._text_centered(label, tag.center, color, self.caption_font)

    def _draw_hover(self) -> None:
        if self.hovered_cell is None:
            return
        cell = self.hovered_cell
        walkable = self.city.is_walkable(cell)
        if self.selection_mode == "pickup":
            color = PICKUP_COLOR if walkable else DANGER
        elif self.selection_mode == "dropoff":
            color = DROPOFF_COLOR if walkable else DANGER
        else:
            color = TEXT if walkable else DANGER
        pygame.draw.rect(self.screen, color, self._cell_rect(cell), width=max(2, self.px(2)))
        lines = self._hover_details(cell, walkable)
        line_height = self.small_font.get_linesize()
        tooltip_width = max(self.small_font.size(line)[0] for line in lines) + self.px(20)
        tooltip_height = self.px(12) + len(lines) * line_height
        mouse_x, mouse_y = pygame.mouse.get_pos()
        tooltip = pygame.Rect(mouse_x + self.px(16), mouse_y + self.px(16), tooltip_width, tooltip_height)
        if tooltip.right > self.map_view_rect.right:
            tooltip.right = mouse_x - self.px(16)
        if tooltip.bottom > self.map_view_rect.bottom:
            tooltip.bottom = mouse_y - self.px(16)
        tooltip.clamp_ip(self.map_view_rect)
        pygame.draw.rect(self.screen, BG, tooltip, border_radius=self.px(6))
        pygame.draw.rect(self.screen, BORDER, tooltip, width=1, border_radius=self.px(6))
        for index, line in enumerate(lines):
            self._text(
                self.screen, line,
                (tooltip.x + self.px(10), tooltip.y + self.px(6) + index * line_height),
                TEXT if index == 0 else MUTED, self.small_font,
            )

    def _hover_details(self, cell: Cell, walkable: bool) -> tuple[str, ...]:
        col, row = cell
        if self.city.is_building(cell):
            building = next(item for item in self.city.buildings if cell in item.cells())
            description = f"{building.kind.title()} building"
        elif self.city.is_restricted(cell):
            description = "No-fly zone"
        elif self.city.is_road(cell):
            description = "Road"
        else:
            description = "Open cell"

        lines = [f"Cell ({col}, {row}) · {description}"]
        if not walkable:
            lines.append("Blocked for flight")
            return tuple(lines)

        active_statuses = ("running", "paused", "waiting", "delivered")
        mission_active = self.simulator.status in active_statuses
        params = self.simulator.params if mission_active else self._mission_parameters()
        package_weight = (
            params.package_weight_kg
            if not mission_active or self.simulator.carries_parcel
            or self.simulator.status == "delivered"
            else 0.0
        )
        if params.weather == "Heavy Rain":
            lines.append("No flight in heavy rain")
            return tuple(lines)
        if validate_package_weight(package_weight, allow_empty=True) is not None:
            lines.append("Package is over the weight limit")
            return tuple(lines)

        adjacent_costs = [
            movement_cost(
                cell, neighbor, params.weather, params.wind_speed_kmh,
                params.wind_direction, package_weight,
            ).route_cost
            for neighbor in (
                (col, row - 1), (col + 1, row), (col, row + 1), (col - 1, row),
            )
            if self.city.is_walkable(neighbor)
        ]
        if adjacent_costs:
            lines.append(f"Avg. step cost: {sum(adjacent_costs) / len(adjacent_costs):.2f}")

        if mission_active:
            for index, route_cell in enumerate(self.simulator.path):
                if route_cell != cell:
                    continue
                if index == 0:
                    lines.append("On route: current cell")
                else:
                    step = movement_cost(
                        self.simulator.path[index - 1], cell, params.weather,
                        params.wind_speed_kmh, params.wind_direction, package_weight,
                    )
                    lines.append(f"On route · step cost: {step.route_cost:.2f}")
                break
        lines.extend(self._search_hover_lines(cell))
        return tuple(lines)

    def _legend_items(self) -> list[tuple[str, str, tuple[int, int, int]]]:
        if self.explain_active:
            return [
                ("marker", "Depot", DEPOT_COLOR),
                ("marker", "Pickup", PICKUP_COLOR),
                ("marker", "Drop-off", DROPOFF_COLOR),
                ("current", "Cell chosen now", TEXT),
                ("fill", "Expanded (closed)", _mix(MAP_GROUND, ASTAR_COLOR, 0.45)),
                ("outline", "Open list (number = f)", ASTAR_COLOR),
                ("outline", "Updated this step", TEXT),
                ("arrow", "Points to parent", (176, 206, 242)),
            ]
        items: list[tuple[str, str, tuple[int, int, int]]] = [
            ("marker", "Depot", DEPOT_COLOR),
            ("marker", "Pickup", PICKUP_COLOR),
            ("marker", "Drop-off", DROPOFF_COLOR),
            ("block", "Building", (100, 116, 140)),
            ("hatch", "No-fly zone", NO_FLY_COLOR),
            ("fill", "Obstacle buffer", _mix(MAP_GROUND, NO_FLY_COLOR, 0.35)),
            ("fill", "Explored by A*", _mix(MAP_GROUND, ASTAR_COLOR, 0.45)),
        ]
        if self._compare_all_finished():
            items += [
                ("solid", f"{SHORT_NAMES[name]} route", ALGORITHM_COLORS[name])
                for name in COMPARE_ALGORITHMS if name in self.compare_all_paths
            ]
        else:
            items += [("solid", "Flown", TEXT), ("dash", "Planned", TEXT)]
        return items

    def _legend_layout(self, width: int) -> list[tuple[int, int, tuple[str, str, tuple[int, int, int]]]]:
        """Place legend items left to right, wrapping to a new row when full.

        Returns (x offset, row index, item) for each item.
        """
        px = self.px
        placed = []
        x = 0
        row = 0
        for item in self._legend_items():
            needed = px(16) + px(6) + self.small_font.size(item[1])[0] + px(18)
            if x and x + needed > width:
                x = 0
                row += 1
            placed.append((x, row, item))
            x += needed
        return placed

    def _legend_row_height(self) -> int:
        return self.small_font.get_height() + self.px(8)

    def _draw_legend(self, rect: pygame.Rect) -> None:
        px = self.px
        row_height = self._legend_row_height()
        for offset, row, (kind, label, color) in self._legend_layout(rect.width):
            x = rect.x + offset
            cy = rect.y + row * row_height + row_height // 2
            swatch = pygame.Rect(x, cy - px(6), px(16), px(12))
            if kind == "marker":
                pygame.draw.circle(self.screen, color, swatch.center, px(6))
            elif kind == "block":
                pygame.draw.rect(self.screen, color, swatch, border_radius=px(3))
            elif kind == "hatch":
                pygame.draw.rect(self.screen, _mix(MAP_GROUND, color, 0.4), swatch)
                pygame.draw.rect(self.screen, color, swatch, width=1)
                pygame.draw.line(self.screen, color, swatch.bottomleft, swatch.topright)
            elif kind == "fill":
                pygame.draw.rect(self.screen, color, swatch, border_radius=px(2))
            elif kind == "solid":
                pygame.draw.line(self.screen, color, (swatch.x, cy), (swatch.right, cy), px(3))
            elif kind == "outline":
                pygame.draw.rect(self.screen, color, swatch, width=max(1, px(2)), border_radius=px(2))
            elif kind == "current":
                pygame.draw.rect(self.screen, _mix(MAP_GROUND, ASTAR_COLOR, 0.7), swatch, border_radius=px(2))
                pygame.draw.rect(self.screen, color, swatch, width=max(2, px(2)), border_radius=px(2))
            elif kind == "arrow":
                pygame.draw.line(self.screen, color, (swatch.right, cy), (swatch.x + px(4), cy), px(2))
                pygame.draw.polygon(self.screen, color, (
                    (swatch.x, cy), (swatch.x + px(6), cy - px(4)), (swatch.x + px(6), cy + px(4)),
                ))
            else:
                pygame.draw.line(self.screen, color, (swatch.x, cy), (swatch.x + px(6), cy), px(2))
                pygame.draw.line(self.screen, color, (swatch.x + px(10), cy), (swatch.right, cy), px(2))
            self._text(
                self.screen, label,
                (swatch.right + px(6), cy - self.small_font.get_height() // 2),
                MUTED, self.small_font,
            )

    def _status_tone(self) -> tuple[str, tuple[int, int, int]]:
        if self.selection_mode is not None:
            label = "pickup" if self.selection_mode == "pickup" else "drop-off"
            color = PICKUP_COLOR if self.selection_mode == "pickup" else DROPOFF_COLOR
            return f"Click an open cell to set the {label} location · Esc to cancel", color
        if self.notice_is_error:
            return self.notice, DANGER
        if self.explain_active:
            return (
                "Explain A* · ← → step · Space play / pause · Home / End · "
                "hover a cell for g, h, f · Esc to exit",
                ASTAR_COLOR,
            )
        if self.simulator.status == "waiting":
            return self.notice, WARNING
        if self.simulator.status == "delivered" or "complete" in self.notice.lower():
            return self.notice, SUCCESS
        return self.notice, INFO

    def _draw_status_bar(self, rect: pygame.Rect) -> None:
        message, color = self._status_tone()
        pygame.draw.rect(self.screen, SURFACE_2, rect, border_radius=self.px(8))
        pygame.draw.rect(self.screen, _mix(BORDER, color, 0.45), rect, width=1, border_radius=self.px(8))
        pygame.draw.circle(self.screen, color, (rect.x + self.px(16), rect.centery), self.px(5))
        self._text(
            self.screen, message,
            (rect.x + self.px(30), rect.centery - self.font.get_height() // 2),
            TEXT, self.font, rect.width - self.px(44),
        )

    # ------------------------------------------------------------------
    # Explain A*: step-by-step replay of one search
    # ------------------------------------------------------------------
    def _explain_inputs_key(self) -> tuple:
        config = self.config
        return (
            self.city.seed, config.pickup, config.dropoff, config.weather,
            config.wind_speed, config.wind_direction, config.package_weight,
            config.battery_capacity, self.explain_leg,
        )

    def _explain_endpoints(self) -> tuple[Cell | None, Cell | None]:
        if self.explain_leg == 1:
            return self.simulator.start_cell, self.config.pickup
        return self.config.pickup, self.config.dropoff

    def _ensure_explain_trace(self) -> None:
        """Re-run A* for the replay whenever the map or the settings change."""
        key = self._explain_inputs_key()
        if key == self.explain_inputs:
            return
        self.explain_inputs = key
        self.explain_trace = None
        self.explain_route = None
        self.explain_error = None
        self.explain_step = 0
        self.explain_playing = False
        self.explain_play_time = 0.0
        self._explain_cache_key = None
        start, goal = self._explain_endpoints()
        if start is None or goal is None:
            missing = "pickup" if self.config.pickup is None else "drop-off"
            self.explain_error = f"Set the {missing} location on the map to replay this leg."
            return

        def search(origin: Cell, target: Cell, weight: float, budget: float) -> RoutePlan:
            return astar_search(
                self.city, origin, target,
                weather=self.config.weather,
                wind_speed_kmh=self.config.wind_speed,
                wind_direction=self.config.wind_direction,
                package_weight_kg=weight,
                battery_budget_percent=budget,
            )

        budget = float(self.config.battery_capacity) - BATTERY_RESERVE_PERCENT
        try:
            if self.explain_leg == 1:
                route = search(start, goal, 0.0, budget)
            else:
                outbound = search(self.simulator.start_cell, start, 0.0, budget)
                route = search(start, goal, self.config.package_weight, budget - outbound.energy_percent)
        except NoSafeRouteError as error:
            self.explain_error = f"A* found no route: {error}"
            return
        if route.trace is None:
            self.explain_error = "Start and goal are the same cell, so there is nothing to search."
            return
        self.explain_route = route
        self.explain_trace = route.trace

    def _explain_view(self) -> tuple[ReplayState, dict[Cell, NodeRecord], dict[Cell, NodeRecord]]:
        """The search at the current step: (state before the decision, closed
        cells after it, open cells after it)."""
        key = (id(self.explain_trace), self.explain_step)
        if getattr(self, "_explain_cache_key", None) == key:
            return self._explain_cache
        state = replay_state(self.explain_trace, self.explain_step)
        step = state.step
        closed = dict(state.closed)
        closed[step.node.cell] = step.node
        open_nodes = {cell: node for cell, node in state.open.items() if cell != step.node.cell}
        for update in step.updates:
            open_nodes[update.cell] = update
        self._explain_cache_key = key
        self._explain_cache = (state, closed, open_nodes)
        return self._explain_cache

    def _explain_last_step(self) -> int:
        return len(self.explain_trace.steps) - 1 if self.explain_trace else 0

    def _enter_explain(self) -> None:
        if self.config.pickup is None:
            self.notice = "Set a pickup location first: Explain A* replays the search from the depot to it."
            self.notice_is_error = True
            return
        self.explain_paused_mission = self.simulator.status in ("running", "waiting")
        if self.explain_paused_mission:
            self.simulator.pause()
        self.selection_mode = None
        self.explain_active = True
        if self.explain_leg == 2 and self.config.dropoff is None:
            self.explain_leg = 1
        self.explain_inputs = None
        self._ensure_explain_trace()
        self.notice = "Explain A*: step through the search to see why each cell was chosen."
        self.notice_is_error = False

    def _exit_explain(self) -> None:
        self.explain_active = False
        self.explain_playing = False
        if getattr(self, "explain_paused_mission", False) and self.simulator.status == "paused":
            self.notice = "Left Explain A*. The delivery is paused; press Resume to continue."
        else:
            self.notice = "Left Explain A*."
        self.notice_is_error = False
        self.explain_paused_mission = False

    def _explain_control(self, key: str) -> None:
        last = self._explain_last_step()
        if key == "explain_play":
            if self.explain_trace is None:
                return
            if not self.explain_playing and self.explain_step >= last:
                self.explain_step = 0
            self.explain_playing = not self.explain_playing
            self.explain_play_time = 0.0
            return
        self.explain_playing = False
        if key == "explain_first":
            self.explain_step = 0
        elif key == "explain_prev":
            self.explain_step = max(0, self.explain_step - 1)
        elif key == "explain_next":
            self.explain_step = min(last, self.explain_step + 1)
        elif key == "explain_last":
            self.explain_step = last
        elif key.startswith("explain_leg:"):
            leg = int(key.split(":", 1)[1])
            if leg == 2 and (self.config.pickup is None or self.config.dropoff is None):
                self.notice = "Set both pickup and drop-off to replay leg 2."
                self.notice_is_error = True
                return
            self.explain_leg = leg
            self._ensure_explain_trace()

    def _advance_explain_playback(self, delta_seconds: float) -> None:
        if not self.explain_playing or self.explain_trace is None:
            return
        interval = 0.25
        self.explain_play_time += delta_seconds
        while self.explain_play_time >= interval:
            self.explain_play_time -= interval
            if self.explain_step >= self._explain_last_step():
                self.explain_playing = False
                break
            self.explain_step += 1

    def _cell_fonts(self) -> tuple[pygame.font.Font, pygame.font.Font]:
        """Fonts sized to the map tiles, for numbers written inside cells."""
        size = max(9, round(self.tile_width * 0.21))
        if size != self.cell_font_size or self.cell_font is None:
            self.cell_font_size = size
            regular = FONT_DIR / FONT_FILES["medium"]
            bold = FONT_DIR / FONT_FILES["semibold"]
            if regular.exists() and bold.exists():
                self.cell_font = pygame.font.Font(str(regular), size)
                self.cell_font_bold = pygame.font.Font(str(bold), round(size * 1.12))
            else:
                self.cell_font = pygame.font.SysFont("segoeui", size)
                self.cell_font_bold = pygame.font.SysFont("segoeuisemibold,segoeui", round(size * 1.12))
        return self.cell_font, self.cell_font_bold

    def _draw_parent_arrow(self, cell: Cell, parent: Cell, color: tuple[int, int, int]) -> None:
        """Short arrow on the edge of ``cell`` pointing back to its parent."""
        cx, cy = self._cell_rect(cell).center
        dx, dy = parent[0] - cell[0], parent[1] - cell[1]
        tile = self.tile_width
        tip = (cx + dx * tile * 0.5, cy + dy * tile * 0.5)
        base = (cx + dx * tile * 0.36, cy + dy * tile * 0.36)
        pygame.draw.line(self.screen, color, base, tip, max(1, self.px(2)))
        head = max(3.0, tile * 0.08)
        side_x, side_y = -dy, dx
        pygame.draw.polygon(self.screen, color, (
            tip,
            (tip[0] - dx * head + side_x * head, tip[1] - dy * head + side_y * head),
            (tip[0] - dx * head - side_x * head, tip[1] - dy * head - side_y * head),
        ))

    def _draw_explain_overlay(self) -> None:
        self._ensure_explain_trace()
        if self.explain_trace is None:
            return
        px = self.px
        state, closed, open_nodes = self._explain_view()
        step = state.step
        current = step.node.cell
        updated = {update.cell for update in step.updates}

        layer = pygame.Surface(self.grid_rect.size, pygame.SRCALPHA)
        for cell in closed:
            alpha = 170 if cell == current else 82
            pygame.draw.rect(layer, (*ASTAR_COLOR, alpha), self._local_cell_rect(cell).inflate(-2, -2))
        for cell in open_nodes:
            pygame.draw.rect(layer, (*ASTAR_COLOR, 26), self._local_cell_rect(cell).inflate(-2, -2))
        self.screen.blit(layer, self.grid_rect.topleft)
        for cell in open_nodes:
            pygame.draw.rect(
                self.screen, ASTAR_COLOR, self._cell_rect(cell).inflate(-px(4), -px(4)),
                width=max(1, px(2)), border_radius=px(3),
            )

        if step.is_goal and self.explain_route is not None:
            points = self._route_points(self.explain_route.path)
            pygame.draw.lines(self.screen, BG, False, points, px(7))
            pygame.draw.lines(self.screen, (150, 196, 246), False, points, px(4))

        for cell, node in {**open_nodes, **closed}.items():
            if node.parent is not None:
                color = (176, 206, 242) if cell in closed else ASTAR_COLOR
                self._draw_parent_arrow(cell, node.parent, color)

        small, bold = self._cell_fonts()
        on_route = set(self.explain_route.path) if step.is_goal and self.explain_route else set()
        if self.tile_width >= 26:
            for cell, node in {**open_nodes, **closed}.items():
                if cell == current or cell in on_route:
                    continue
                center = self._cell_rect(cell).center
                color = TEXT if cell in open_nodes else (196, 212, 232)
                self._text_centered(f"{node.f:.2f}", center, color, small)

        for cell in updated:
            pygame.draw.rect(
                self.screen, TEXT, self._cell_rect(cell).inflate(-px(4), -px(4)),
                width=max(1, px(2)), border_radius=px(3),
            )
        current_rect = self._cell_rect(current)
        pygame.draw.rect(self.screen, BG, current_rect.inflate(px(2), px(2)), width=max(2, px(3)), border_radius=px(4))
        pygame.draw.rect(self.screen, TEXT, current_rect.inflate(-px(1), -px(1)), width=max(2, px(3)), border_radius=px(4))
        if self.tile_width >= 26 and not step.is_goal:
            self._text_centered(f"{step.node.f:.2f}", current_rect.center, TEXT, bold)

    def _panel_button(
        self, key: str, rect: pygame.Rect, label: str,
        enabled: bool = True, selected: bool = False,
    ) -> None:
        px = self.px
        if selected:
            fill = SURFACE_3
        elif enabled and self._control_highlighted(key, rect):
            fill = _mix(SURFACE_2, SURFACE_3, 0.7)
        else:
            fill = SURFACE_2
        pygame.draw.rect(self.screen, fill, rect, border_radius=px(8))
        pygame.draw.rect(
            self.screen, ASTAR_COLOR if selected else BORDER, rect,
            width=2 if selected else 1, border_radius=px(8),
        )
        font = self.strong_font if selected else self.small_font
        color = TEXT if selected else (MUTED if enabled else SUBTLE)
        label_width = min(font.size(label)[0], rect.width - px(12))
        self._text(
            self.screen, label,
            (rect.centerx - label_width // 2, rect.centery - font.get_height() // 2),
            color, font, rect.width - px(12),
        )
        if enabled:
            self.hitboxes.append((key, rect))

    def _explain_reason(self, state: ReplayState) -> list[str]:
        """Plain-language explanation of the decision taken at this step."""
        node = state.step.node
        if state.step.is_goal:
            length = len(self.explain_route.path) if self.explain_route else 0
            return [
                "The goal came out of the open list, so no cheaper route can exist: "
                f"its cost g = {node.g:.2f} is final (h = 0, so f = g).",
                f"Follow the arrows back from the goal to read the route ({length} cells).",
            ]
        lines = []
        if node.parent is None:
            lines.append(
                f"The search starts here. Nothing has been flown yet, so g = 0 and f = h = {node.h:.2f}."
            )
        else:
            parent = state.closed.get(node.parent)
            if parent is not None:
                lines.append(
                    f"g = {parent.g:.2f} at {node.parent} + step cost {node.g - parent.g:.2f}. "
                    f"h = {round(node.h / self.explain_trace.step_lower_bound)} cells to goal "
                    f"× {self.explain_trace.step_lower_bound:.2f}."
                )
            count = len(state.candidates)
            ties = [other for other in state.candidates if abs(other.f - node.f) < 1e-9]
            if count == 1:
                lines.append("It is the only cell in the open list.")
            else:
                lines.append(f"It has the lowest f of the {count} cells in the open list.")
            if len(ties) > 1:
                lines.append(
                    f"{len(ties)} cells share f = {node.f:.2f}; A* takes the smallest (column, row) first."
                )
        return lines

    def _draw_explain_panel(self, rect: pygame.Rect) -> None:
        px = self.px
        self._ensure_explain_trace()
        y = self._card(rect, "A* step by step")
        close = pygame.Rect(0, 0, self.small_font.size("Close")[0] + px(24), self.h2_font.get_height() + px(4))
        close.topright = (rect.right - px(14), rect.y + px(12))
        self._panel_button("explain_exit", close, "Close")
        x = rect.x + px(16)
        width = rect.width - px(32)
        line_height = self.small_font.get_linesize()

        # Leg selector.
        half = (width - px(8)) // 2
        leg_two_ready = self.config.pickup is not None and self.config.dropoff is not None
        for leg, label in ((1, "Leg 1 · Depot → Pickup"), (2, "Leg 2 · Pickup → Drop-off")):
            button = pygame.Rect(x + (leg - 1) * (half + px(8)), y, half, px(36))
            self._panel_button(
                f"explain_leg:{leg}", button, label,
                enabled=leg == 1 or leg_two_ready, selected=self.explain_leg == leg,
            )
        y += px(36) + px(12)

        trace = self.explain_trace
        if trace is None or self.explain_route is None:
            for part in self._wrap(self.explain_error or "Nothing to replay.", self.font, width):
                self._text(self.screen, part, (x, y), DANGER, self.font)
                y += self.font.get_linesize()
            return

        route = self.explain_route
        summary = (
            f"{trace.start} → {trace.goal} · {route.expanded_nodes} cells expanded · "
            f"route cost {route.route_cost:.2f} · {len(route.path) - 1} steps"
        )
        for part in self._wrap(summary, self.small_font, width):
            self._text(self.screen, part, (x, y), MUTED, self.small_font)
            y += line_height
        if self.config.moving_birds or self.config.other_drones:
            self._text(
                self.screen, "Moving birds and drones are not part of this replay.",
                (x, y), SUBTLE, self.caption_font, width,
            )
            y += self.caption_font.get_linesize()
        y += px(8)

        # Step counter and seek bar.
        last = self._explain_last_step()
        state = self._explain_view()[0]
        step = state.step
        self._text(self.screen, f"Step {self.explain_step + 1} of {last + 1}", (x, y), TEXT, self.strong_font)
        kind = "Goal reached" if step.is_goal else ("Start" if self.explain_step == 0 else "Expand")
        self._text_right(kind.upper(), x + width, y + px(2), ASTAR_COLOR, self.caption_font)
        y += self.strong_font.get_linesize() + px(4)
        seek = pygame.Rect(x, y, width, px(22))
        track = pygame.Rect(seek.x, seek.centery - px(3), seek.width, px(6))
        ratio = self.explain_step / last if last else 1.0
        pygame.draw.rect(self.screen, SURFACE_3, track, border_radius=px(3))
        pygame.draw.rect(
            self.screen, ASTAR_COLOR,
            pygame.Rect(track.x, track.y, max(px(6), int(track.width * ratio)), track.height),
            border_radius=px(3),
        )
        pygame.draw.circle(self.screen, TEXT, (track.x + int(track.width * ratio), track.centery), px(8))
        self.hitboxes.append(("explain_seek", seek))
        y += seek.height + px(8)

        # Playback controls.
        labels = (
            ("explain_first", "First"), ("explain_prev", "‹ Back"),
            ("explain_play", "Pause" if self.explain_playing else "Play"),
            ("explain_next", "Next ›"), ("explain_last", "Last"),
        )
        gap = px(6)
        button_width = (width - gap * (len(labels) - 1)) // len(labels)
        for index, (key, label) in enumerate(labels):
            button = pygame.Rect(x + index * (button_width + gap), y, button_width, px(36))
            self._panel_button(key, button, label, selected=key == "explain_play" and self.explain_playing)
        y += px(36) + px(14)

        # Decision card.
        node = step.node
        heading = (
            f"Goal reached at {node.cell}" if step.is_goal
            else f"Expand cell {node.cell}"
        )
        reasons = [part for line in self._explain_reason(state) for part in self._wrap(line, self.small_font, width - px(28))]
        chip_height = self.strong_font.get_height() + px(10)
        box_height = (
            px(12) + self.strong_font.get_linesize() + px(8) + chip_height + px(10)
            + len(reasons) * line_height + px(12)
        )
        box = pygame.Rect(x, y, width, box_height)
        pygame.draw.rect(self.screen, SURFACE_2, box, border_radius=px(8))
        pygame.draw.rect(
            self.screen, ASTAR_COLOR,
            pygame.Rect(box.x, box.y + px(8), px(3), box.height - px(16)), border_radius=px(2),
        )
        inner_x = box.x + px(14)
        text_y = box.y + px(12)
        self._text(self.screen, heading, (inner_x, text_y), TEXT, self.strong_font)
        text_y += self.strong_font.get_linesize() + px(8)
        chip_x = inner_x
        for label, value in (("g", node.g), ("h", node.h), ("f", node.f)):
            text = f"{label} = {value:.2f}"
            chip = pygame.Rect(chip_x, text_y, self.strong_font.size(text)[0] + px(18), chip_height)
            pygame.draw.rect(self.screen, SURFACE_3 if label != "f" else _mix(SURFACE_3, ASTAR_COLOR, 0.35), chip, border_radius=px(6))
            self._text_centered(text, chip.center, TEXT, self.strong_font)
            chip_x = chip.right + px(8)
        text_y += chip_height + px(10)
        for part in reasons:
            self._text(self.screen, part, (inner_x, text_y), MUTED, self.small_font)
            text_y += line_height
        y = box.bottom + px(14)

        footer_lines = [
            part
            for line in (
                "g = cost flown so far · f = g + h",
                f"h = Manhattan cells to goal × cheapest step ({trace.step_lower_bound:.2f})",
            )
            for part in self._wrap(line, self.caption_font, width)
        ]
        footer_top = rect.bottom - px(14) - len(footer_lines) * self.caption_font.get_linesize()

        # Neighbours handled after this decision.
        if not step.is_goal:
            self._text(self.screen, "NEIGHBOURS UPDATED BY THIS STEP", (x, y), MUTED, self.caption_font)
            y += self.caption_font.get_linesize() + px(4)
            if not step.updates:
                self._text(
                    self.screen, "None: the neighbours are blocked, closed or already cheaper.",
                    (x, y), SUBTLE, self.small_font, width,
                )
                y += line_height
            for update, improved in zip(step.updates, step.improved):
                if y + line_height > footer_top - px(60):
                    break
                tag = "better path" if improved else "added"
                self._text(self.screen, f"{update.cell}", (x, y), TEXT, self.small_font)
                self._text(self.screen, tag, (x + px(78), y), INFO if improved else MUTED, self.small_font)
                self._text_right(
                    f"{update.g:.2f} + {update.h:.2f} = {update.f:.2f}", x + width, y,
                    TEXT, self.small_font,
                )
                y += line_height
            y += px(12)

        # Open list (what A* chose from).
        if y + px(60) < footer_top:
            self._text(
                self.screen, "OPEN LIST BEFORE THIS STEP · LOWEST f FIRST",
                (x, y), MUTED, self.caption_font, width,
            )
            y += self.caption_font.get_linesize() + px(4)
            columns = (("Cell", x + px(10), False), ("g", x + width * 0.55, True),
                       ("h", x + width * 0.77, True), ("f", x + width - px(10), True))
            for label, column_x, right in columns:
                if right:
                    self._text_right(label, int(column_x), y, SUBTLE, self.caption_font)
                else:
                    self._text(self.screen, label, (int(column_x), y), SUBTLE, self.caption_font)
            y += self.caption_font.get_linesize() + px(2)
            row_height = line_height + px(4)
            available_rows = max(1, (footer_top - px(10) - y) // row_height)
            candidates = state.candidates
            shown = candidates if len(candidates) <= available_rows else candidates[:available_rows - 1]
            for index, candidate in enumerate(shown):
                row = pygame.Rect(x, y, width, row_height)
                if index == 0:
                    pygame.draw.rect(self.screen, _mix(SURFACE_2, ASTAR_COLOR, 0.3), row, border_radius=px(5))
                elif index % 2 == 0:
                    pygame.draw.rect(self.screen, SURFACE_2, row, border_radius=px(5))
                text_y = y + (row_height - self.small_font.get_height()) // 2
                font = self.strong_font if index == 0 else self.small_font
                label = f"{candidate.cell}" + ("  ← chosen" if index == 0 else "")
                self._text(self.screen, label, (x + px(10), text_y), TEXT, font)
                for value, (_, column_x, _) in zip((candidate.g, candidate.h, candidate.f), columns[1:]):
                    self._text_right(f"{value:.2f}", int(column_x), text_y, TEXT if index == 0 else MUTED, font)
                y += row_height
            if len(shown) < len(candidates):
                self._text(
                    self.screen, f"+ {len(candidates) - len(shown)} more in the open list",
                    (x + px(10), y + px(2)), SUBTLE, self.small_font,
                )

        for index, part in enumerate(footer_lines):
            self._text(
                self.screen, part, (x, footer_top + index * self.caption_font.get_linesize()),
                SUBTLE, self.caption_font,
            )

    def _search_hover_lines(self, cell: Cell) -> list[str]:
        """g, h, f and parent of a cell, from the replay or the live A* search."""
        if self.explain_active:
            if self.explain_trace is None:
                return []
            _, closed, open_nodes = self._explain_view()
            node = closed.get(cell) or open_nodes.get(cell)
            if node is None:
                return ["A*: not reached yet at this step"]
            status = "expanded" if cell in closed else "in open list"
        else:
            trace = self.simulator.search_trace
            if trace is None or not self._show_explored_cells():
                return []
            node = self._final_search_records(trace).get(cell)
            if node is None:
                return []
            status = "expanded" if cell in self.simulator.explored_cells else "in open list"
        lines = [f"A* {status}: g {node.g:.2f} + h {node.h:.2f} = f {node.f:.2f}"]
        lines.append("Start of the search" if node.parent is None else f"Reached from {node.parent}")
        return lines

    def _final_search_records(self, trace: AStarTrace) -> dict[Cell, NodeRecord]:
        if getattr(self, "_final_records_key", None) is not trace:
            records: dict[Cell, NodeRecord] = {trace.start: trace.start_node}
            for step in trace.steps:
                for update in step.updates:
                    records[update.cell] = update
            self._final_records_key = trace
            self._final_records = records
        return self._final_records

    # ------------------------------------------------------------------
    # Right panel: analytics
    # ------------------------------------------------------------------
    def _comparison_mode(self) -> bool:
        return (
            self.compare_all_running
            or bool(self.compare_all_results)
            or self.config.algorithm == "Compare All"
        )

    def _measured_comparison(self) -> PlannerComparison:
        result = self.simulator.result
        return PlannerComparison(
            result.distance_meters,
            result.route_cost,
            result.battery_consumed_percent,
            result.delivery_time_minutes * 60.0,
            planning_seconds=result.planner_time_seconds,
            search_effort=result.search_effort,
            replans=result.replanning_count,
            measured=True,
        )

    def _comparison_entries(self) -> list[tuple[str, PlannerComparison | None, str]]:
        """Return (algorithm, data, state) for each column of the comparison table.

        Only algorithms that actually flew get numbers, so every value in the
        table is a measured result. State is one of: running, queued, done,
        failed, none (not run).
        """
        entries: list[tuple[str, PlannerComparison | None, str]] = []
        compare_mode = self._comparison_mode()
        for algorithm in COMPARE_ALGORITHMS:
            data: PlannerComparison | None = None
            state = "none"
            if compare_mode:
                if algorithm in self.compare_all_results:
                    data = self.compare_all_results[algorithm]
                    state = "failed" if data.error else "done"
                elif self.compare_all_running:
                    running = COMPARE_ALGORITHMS[self.compare_all_index]
                    state = "running" if algorithm == running else "queued"
            elif self.simulator.params.algorithm == algorithm:
                status = self.simulator.status
                planned = self.simulator.planner_comparisons.get(algorithm)
                if status == "delivered":
                    data, state = self._measured_comparison(), "done"
                elif status == "aborted":
                    data = PlannerComparison(None, None, None, None, self.simulator.message)
                    state = "failed"
                elif status in ("running", "paused", "waiting"):
                    state = "running"
                elif planned is not None and planned.error is not None:
                    data, state = planned, "failed"
            entries.append((algorithm, data, state))
        return entries

    def _draw_analytics(self, rect: pygame.Rect) -> None:
        if self.explain_active:
            self._draw_explain_panel(rect)
            return
        gap = self.px(14)
        live_height = self.px(262)
        live_rect = pygame.Rect(rect.x, rect.y, rect.width, min(live_height, rect.height))
        self._draw_live_mission(live_rect)
        remaining = pygame.Rect(rect.x, live_rect.bottom + gap, rect.width, rect.bottom - live_rect.bottom - gap)
        if remaining.height <= self.px(120):
            return
        insight_height = self.px(170)
        if remaining.height - insight_height - gap >= self.px(400):
            comparison_rect = pygame.Rect(
                remaining.x, remaining.y, remaining.width, remaining.height - insight_height - gap,
            )
            self._draw_comparison(comparison_rect)
            self._draw_insight(pygame.Rect(
                remaining.x, comparison_rect.bottom + gap, remaining.width, insight_height,
            ))
        else:
            self._draw_comparison(remaining)

    def _draw_live_mission(self, rect: pygame.Rect) -> None:
        px = self.px
        status_label, status_color = STATUS_LABELS.get(self.simulator.status, ("Idle", SUBTLE))
        y = self._card(rect, "Live mission")
        chip_width = self.caption_font.size(status_label.upper())[0] + px(26)
        chip = pygame.Rect(0, rect.y + px(14), chip_width, self.h2_font.get_height())
        chip.right = rect.right - px(16)
        pygame.draw.rect(self.screen, SURFACE_2, chip, border_radius=chip.height // 2)
        pygame.draw.circle(self.screen, status_color, (chip.x + px(11), chip.centery), px(4))
        self._text(
            self.screen, status_label.upper(),
            (chip.x + px(19), chip.centery - self.caption_font.get_height() // 2),
            TEXT, self.caption_font,
        )
        x = rect.x + px(16)
        width = rect.width - px(32)

        if self.simulator.status == "idle":
            algorithm = self.config.algorithm
        else:
            algorithm = self._flying_algorithm()
        pygame.draw.circle(
            self.screen, ALGORITHM_COLORS[algorithm],
            (x + px(5), y + self.strong_font.get_height() // 2), px(5),
        )
        self._text(self.screen, algorithm, (x + px(16), y), TEXT, self.strong_font, width // 2)
        if self.simulator.status in ("idle",):
            leg = "Not started"
        elif self.simulator.status == "delivered":
            leg = "Delivered"
        elif self.simulator.status == "aborted":
            leg = "Mission aborted"
        elif self.simulator.carries_parcel:
            leg = "Leg 2 · pickup → drop-off"
        else:
            leg = "Leg 1 · depot → pickup"
        self._text_right(leg, x + width, y + px(1), MUTED, self.small_font)
        y += self.strong_font.get_height() + px(12)

        # Battery bar with the 15% reserve marked.
        battery = self.simulator.battery_remaining if self.simulator.status != "idle" else float(self.config.battery_capacity)
        self._text(self.screen, "Battery remaining", (x, y), MUTED, self.small_font)
        self._text_right(f"{battery:.1f}%", x + width, y - px(1), TEXT, self.strong_font)
        y += self.small_font.get_height() + px(6)
        bar = pygame.Rect(x, y, width, px(10))
        pygame.draw.rect(self.screen, SURFACE_2, bar, border_radius=px(5))
        bar_color = SUCCESS if battery > 50 else WARNING if battery > 25 else DANGER
        fill = pygame.Rect(bar.x, bar.y, max(px(4), int(bar.width * battery / 100)), bar.height)
        pygame.draw.rect(self.screen, bar_color, fill, border_radius=px(5))
        reserve_x = bar.x + int(bar.width * BATTERY_RESERVE_PERCENT / 100)
        pygame.draw.line(self.screen, TEXT, (reserve_x, bar.y - px(3)), (reserve_x, bar.bottom + px(2)), px(2))
        y = bar.bottom + px(4)
        self._text(
            self.screen, f"{BATTERY_RESERVE_PERCENT:.0f}% safety reserve",
            (reserve_x - px(2), y), SUBTLE, self.caption_font,
        )
        y += self.caption_font.get_height() + px(10)

        # Four stat tiles.
        tiles = (
            ("Sim time", _format_clock(self.simulator.elapsed_seconds)),
            ("Distance", f"{self.simulator.distance_meters / 1000:.2f} km"),
            ("Route cost", f"{self.simulator.route_cost:.2f}"),
            ("Replans", str(self.simulator.replanning_count)),
        )
        tile_gap = px(8)
        tile_width = (width - tile_gap * 3) // 4
        tile_height = max(px(20), rect.bottom - px(14) - y)
        for index, (label, value) in enumerate(tiles):
            tile = pygame.Rect(x + index * (tile_width + tile_gap), y, tile_width, tile_height)
            pygame.draw.rect(self.screen, SURFACE_2, tile, border_radius=px(8))
            self._text(self.screen, label, (tile.x + px(8), tile.y + px(7)), MUTED, self.caption_font, tile.width - px(12))
            self._text(
                self.screen, value,
                (tile.x + px(8), tile.bottom - px(8) - self.metric_font.get_height()),
                TEXT, self.metric_font, tile.width - px(12),
            )

    def _draw_comparison(self, rect: pygame.Rect) -> None:
        px = self.px
        compare_mode = self._comparison_mode()
        title = "Algorithm comparison"
        entries = self._comparison_entries()
        if self.compare_all_running:
            subtitle = "Each algorithm flies the delivery in turn"
        elif compare_mode and self.compare_all_results:
            subtitle = "Measured results of all three flights"
        elif compare_mode:
            subtitle = "Start Compare All to fill the table"
        elif any(state == "done" for _, _, state in entries):
            subtitle = "Measured results · use Compare All for all three"
        else:
            subtitle = "Results appear when the delivery finishes"
        y = self._card(rect, title)
        x = rect.x + px(16)
        width = rect.width - px(32)
        self._text(self.screen, subtitle, (x, y - px(6)), MUTED, self.small_font, width)
        y += self.small_font.get_height() + px(6)

        rows: list[tuple[str, callable, callable]] = [
            ("Route cost", lambda c: c.route_cost, lambda v: f"{v:.2f}"),
            ("Distance", lambda c: c.distance_meters, lambda v: f"{v:,.0f} m"),
            ("Battery used", lambda c: c.battery_used_percent, lambda v: f"{v:.1f}%"),
            ("Flight time", lambda c: c.duration_seconds, _format_clock),
            ("Planning time", lambda c: c.planning_seconds, _format_ms),
            ("Search effort", lambda c: c.search_effort, lambda v: f"{v:,}"),
            ("Replans", lambda c: c.replans, lambda v: str(v)),
        ]
        metric_width = int(width * 0.34)
        column_width = (width - metric_width) // len(entries)
        header_height = px(46)

        # Column headers: colour chip + name + data source.
        state_labels = {
            "running": ("flying", INFO), "queued": ("queued", SUBTLE),
            "done": ("measured", SUCCESS), "failed": ("failed", DANGER),
            "none": ("not run", SUBTLE),
        }
        for index, (algorithm, _, state) in enumerate(entries):
            column_x = x + metric_width + index * column_width
            header = pygame.Rect(column_x + px(2), y, column_width - px(4), header_height)
            pygame.draw.rect(self.screen, SURFACE_2, header, border_radius=px(6))
            pygame.draw.rect(
                self.screen, ALGORITHM_COLORS[algorithm],
                pygame.Rect(header.x, header.y, header.width, px(3)),
                border_top_left_radius=px(6), border_top_right_radius=px(6),
            )
            self._text_centered(
                SHORT_NAMES[algorithm], (header.centerx, header.y + px(17)), TEXT, self.strong_font,
            )
            label, color = state_labels[state]
            self._text_centered(label, (header.centerx, header.y + px(34)), color, self.caption_font)
        self._text(
            self.screen, "METRIC", (x, y + header_height - self.caption_font.get_height() - px(6)),
            SUBTLE, self.caption_font,
        )
        y += header_height + px(4)

        row_height = px(30)
        for row_index, (label, getter, formatter) in enumerate(rows):
            row_rect = pygame.Rect(x, y, width, row_height)
            if row_index % 2 == 0:
                pygame.draw.rect(self.screen, _mix(SURFACE, SURFACE_2, 0.55), row_rect, border_radius=px(4))
            text_y = y + (row_height - self.small_font.get_height()) // 2
            self._text(self.screen, label, (x + px(8), text_y), MUTED, self.small_font, metric_width - px(10))

            values: list[float | None] = []
            for _, data, state in entries:
                value = None
                if data is not None and data.error is None:
                    value = getter(data)
                values.append(value)
            numeric = [value for value in values if value is not None]
            best = min(numeric) if len(numeric) >= 2 and len(set(round(v, 6) for v in numeric)) > 1 else None

            for index, ((_, data, state), value) in enumerate(zip(entries, values)):
                center_x = x + metric_width + index * column_width + column_width // 2
                if value is None:
                    self._text_centered("—", (center_x, row_rect.centery), SUBTLE, self.small_font)
                    continue
                text = formatter(value)
                measured = state == "done"
                is_best = best is not None and abs(value - best) < 1e-6
                font = self.strong_font if is_best else self.small_font
                color = TEXT if measured or is_best else MUTED
                drawn = self._text_centered(text, (center_x, row_rect.centery), color, font)
                if is_best:
                    self._draw_star((drawn.x - px(9), row_rect.centery), px(5))
            y += row_height

        # Result row.
        result_rect = pygame.Rect(x, y, width, row_height)
        self._text(
            self.screen, "Result",
            (x + px(8), y + (row_height - self.small_font.get_height()) // 2),
            MUTED, self.small_font,
        )
        result_labels = {
            "running": ("Flying", INFO), "queued": ("Queued", SUBTLE),
            "done": ("Done", SUCCESS), "failed": ("Failed", DANGER),
            "none": ("Not run", SUBTLE),
        }
        for index, (_, _, state) in enumerate(entries):
            label, color = result_labels[state]
            center_x = x + metric_width + index * column_width + column_width // 2
            self._text_centered(label, (center_x, result_rect.centery), color, self.strong_font)
        y += row_height + px(8)

        footnote = (
            "Lower is better; star marks the best. Search effort = nodes expanded "
            "by A*, or candidate routes scored by GA and SA."
        )
        for line in self._wrap(footnote, self.caption_font, width):
            self._text(self.screen, line, (x, y), SUBTLE, self.caption_font)
            y += self.caption_font.get_linesize()
        y += px(14)

        # Two small bar charts: one metric each, so each has a single scale.
        chart_height = rect.bottom - px(16) - y
        if chart_height >= px(84):
            chart_gap = px(16)
            chart_width = (width - chart_gap) // 2
            self._draw_bar_chart(
                pygame.Rect(x, y, chart_width, chart_height), "Route cost",
                [(name, data.route_cost if data and not data.error else None) for name, data, _ in entries],
                lambda v: f"{v:.1f}",
            )
            self._draw_bar_chart(
                pygame.Rect(x + chart_width + chart_gap, y, chart_width, chart_height), "Flight time",
                [(name, data.duration_seconds if data and not data.error else None) for name, data, _ in entries],
                _format_clock,
            )

    def _draw_star(self, center: tuple[int, int], radius: int) -> None:
        from math import cos, pi
        points = []
        for index in range(10):
            angle = -pi / 2 + index * pi / 5
            distance = radius if index % 2 == 0 else radius * 0.45
            points.append((center[0] + cos(angle) * distance, center[1] + sin(angle) * distance))
        pygame.draw.polygon(self.screen, WARNING, points)

    def _draw_bar_chart(
        self, rect: pygame.Rect, title: str,
        values: list[tuple[str, float | None]], formatter,
    ) -> None:
        px = self.px
        self._text(self.screen, title.upper(), (rect.x, rect.y), MUTED, self.caption_font, rect.width)
        top = rect.y + self.caption_font.get_height() + px(8)
        numeric = [value for _, value in values if value is not None]
        maximum = max(numeric) if numeric else 0.0
        label_width = px(26)
        bar_height = max(px(8), min(px(18), (rect.bottom - top) // len(values) - px(8)))
        row_step = bar_height + px(8)
        for index, (algorithm, value) in enumerate(values):
            row_y = top + index * row_step
            self._text(
                self.screen, SHORT_NAMES[algorithm],
                (rect.x, row_y + (bar_height - self.small_font.get_height()) // 2),
                MUTED, self.small_font,
            )
            track = pygame.Rect(rect.x + label_width, row_y, rect.width - label_width, bar_height)
            if value is None or maximum <= 0:
                self._text(
                    self.screen, "—",
                    (track.x, row_y + (bar_height - self.small_font.get_height()) // 2),
                    SUBTLE, self.small_font,
                )
                continue
            value_text = formatter(value)
            value_width = self.small_font.size(value_text)[0] + px(6)
            bar_width = max(px(4), int((track.width - value_width) * value / maximum))
            bar = pygame.Rect(track.x, track.y, bar_width, bar_height)
            pygame.draw.rect(
                self.screen, ALGORITHM_COLORS[algorithm], bar,
                border_top_right_radius=px(4), border_bottom_right_radius=px(4),
            )
            self._text(
                self.screen, value_text,
                (bar.right + px(6), row_y + (bar_height - self.small_font.get_height()) // 2),
                TEXT, self.small_font,
            )

    def _insight_lines(self) -> list[str]:
        entries = self._comparison_entries()
        usable = {
            name: data for name, data, state in entries
            if data is not None and data.error is None and data.route_cost is not None
        }
        failed = [SHORT_NAMES[name] for name, data, state in entries if state == "failed"]
        if not usable:
            if self.simulator.is_active or self.compare_all_running:
                lines = ["Findings appear when the delivery finishes."]
            else:
                lines = ["Set pickup and drop-off, then start a mission to see the results."]
            if failed:
                lines.append(f"No safe route for: {', '.join(failed)}.")
            return lines

        if len(usable) == 1:
            name, data = next(iter(usable.items()))
            lines = [
                f"{name} delivered over {data.distance_meters:,.0f} m "
                f"in {_format_clock(data.duration_seconds or 0.0)}.",
            ]
            if data.planning_seconds is not None and data.search_effort is not None:
                effort = "nodes expanded" if name == "A* Search" else "routes scored"
                lines.append(
                    f"Planning took {_format_ms(data.planning_seconds)} "
                    f"({data.search_effort:,} {effort})."
                )
            if data.replans:
                lines.append(f"The route was recalculated {data.replans} times in flight.")
            lines.append("Run Compare All to compare it with the other two algorithms.")
            return lines

        lines = []
        flights = {
            name: data for name, data in usable.items()
            if data.duration_seconds is not None
        }
        if len(flights) >= 2:
            shortest = min(data.duration_seconds for data in flights.values())
            # Flights within a second of each other count as equally fast.
            leaders = [
                name for name, data in flights.items()
                if data.duration_seconds - shortest < 1.0
            ]
            clock = _format_clock(shortest)
            if len(leaders) == len(flights):
                lines.append(f"All flights took the same time ({clock}).")
            else:
                names = " and ".join(SHORT_NAMES[name] for name in leaders)
                lines.append(f"{names} delivered fastest, in {clock}.")
            for name, data in flights.items():
                if name in leaders:
                    continue
                extra = data.duration_seconds - shortest
                line = (
                    f"{SHORT_NAMES[name]} took {_format_clock(extra)} longer "
                    f"({extra / shortest * 100:+.0f}%)"
                )
                if data.replans:
                    line += f", with {data.replans} replan{'s' if data.replans != 1 else ''}"
                lines.append(line + ".")
        if failed:
            lines.append(f"No safe route for: {', '.join(failed)}.")
        return lines

    def _draw_insight(self, rect: pygame.Rect) -> None:
        px = self.px
        y = self._card(rect, "Key findings")
        x = rect.x + px(16)
        width = rect.width - px(32)
        line_height = self.small_font.get_linesize()
        for line in self._insight_lines():
            wrapped = self._wrap(line, self.small_font, width - px(14))
            if y + line_height * len(wrapped) > rect.bottom - px(10):
                break
            pygame.draw.circle(self.screen, SUBTLE, (x + px(3), y + line_height // 2), px(3))
            for part in wrapped:
                self._text(self.screen, part, (x + px(14), y), TEXT, self.small_font)
                y += line_height
            y += px(4)

    # ------------------------------------------------------------------
    # Frame
    # ------------------------------------------------------------------
    def _draw(self) -> None:
        self._update_scale()
        self.screen.fill(BG)
        panels = self._layout()
        self._draw_header()
        self._draw_settings(panels["settings"])
        self._draw_map(panels["map"])
        self._draw_analytics(panels["compare"])
        pygame.display.flip()

    # ------------------------------------------------------------------
    # Interaction
    # ------------------------------------------------------------------
    def _set_slider(self, key: str, mouse_x: int, rect: pygame.Rect) -> None:
        if self.simulator.is_active and key in ("weight", "battery"):
            return
        ratio = _clamp((mouse_x - rect.left) / max(1, rect.width), 0, 1)
        if key == "weight":
            self.config.package_weight = round((0.5 + ratio * 7.5) * 10) / 10
        elif key == "battery":
            value = int(round((20 + ratio * 80) / 5) * 5)
            self.config.battery_capacity = int(_clamp(value, 20, 100))
        elif key == "wind_speed":
            self.config.wind_speed = int(round(ratio * 60))
        elif key == "explain_seek":
            self.explain_playing = False
            self.explain_step = round(ratio * self._explain_last_step())

    def _set_selection_mode(self, mode: str) -> None:
        self.selection_mode = mode
        label = "pickup" if mode == "pickup" else "drop-off"
        self.notice = f"Click an open city cell to set the {label} location."
        self.notice_is_error = False

    def _attempt_location(self, cell: Cell | None) -> None:
        if self.selection_mode is None:
            return
        success, message = self.config.choose_location(self.selection_mode, cell, self.city)
        self.notice = message
        self.notice_is_error = not success
        if success:
            self.selection_mode = None

    def _mission_parameters(self, algorithm: str | None = None) -> MissionParameters:
        return MissionParameters(
            package_weight_kg=self.config.package_weight,
            battery_capacity_percent=float(self.config.battery_capacity),
            weather=self.config.weather,
            wind_speed_kmh=self.config.wind_speed,
            wind_direction=self.config.wind_direction,
            birds_enabled=self.config.moving_birds,
            drones_enabled=self.config.other_drones,
            algorithm=algorithm or self.config.algorithm,
        )

    def _activate(self, key: str) -> None:
        locked_keys = ("set_pickup", "set_dropoff", "shuffle_map")
        if self.simulator.is_active and (key.startswith("algo:") or key in locked_keys):
            self.notice = "Algorithm, map and mission locations are locked during delivery."
            self.notice_is_error = True
            return

        if key == "explain":
            if self.explain_active:
                self._exit_explain()
            else:
                self._enter_explain()
            return
        if key == "explain_exit":
            self._exit_explain()
            return
        if key.startswith("explain_"):
            self._explain_control(key)
            return
        if self.explain_active and key in ("start", "resume", "reset"):
            self._exit_explain()

        message: str | None = None
        if key == "shuffle_map":
            self._shuffle_map()
        elif key.startswith("algo:"):
            algorithm = key.split(":", 1)[1]
            self._clear_compare_all()
            self.config.algorithm = algorithm
            message = f"Algorithm set to {algorithm}."
        elif key.startswith("weather:"):
            self.config.weather = key.split(":", 1)[1]
            message = f"Weather set to {self.config.weather}."
        elif key in ("wind_prev", "wind_next"):
            index = DIRECTIONS.index(self.config.wind_direction)
            step = 1 if key == "wind_next" else -1
            self.config.wind_direction = DIRECTIONS[(index + step) % len(DIRECTIONS)]
            message = f"Wind direction set to {self.config.wind_direction}."
        elif key == "set_pickup":
            self._set_selection_mode("pickup")
        elif key == "set_dropoff":
            self._set_selection_mode("dropoff")
        elif key == "birds":
            self.config.moving_birds = not self.config.moving_birds
            message = f"Moving birds {'enabled' if self.config.moving_birds else 'disabled'}."
        elif key == "other_drones":
            self.config.other_drones = not self.config.other_drones
            message = f"Other drones {'enabled' if self.config.other_drones else 'disabled'}."
        elif key == "start":
            if self.config.pickup is None or self.config.dropoff is None:
                self.notice = "Set both pickup and drop-off locations before starting."
                self.notice_is_error = True
                return
            self.selection_mode = None
            if self.config.algorithm == "Compare All":
                self._start_compare_all()
                return
            self._clear_compare_all()
            success, start_message = self.simulator.start(
                self.config.pickup, self.config.dropoff, self._mission_parameters()
            )
            self.notice = start_message
            self.notice_is_error = not success
        elif key == "pause":
            self.simulator.pause()
            self.notice = self.simulator.message
            self.notice_is_error = False
        elif key == "resume":
            self.simulator.resume()
            self.notice = self.simulator.message
            self.notice_is_error = False
        elif key == "reset_sim":
            self._clear_compare_all()
            self.simulator.reset()
            self.notice = "Run reset; mission settings and locations were kept."
            self.notice_is_error = False
        elif key == "reset":
            if self.city.seed is not None:
                self._set_city(CityGrid())
            self._clear_compare_all()
            self.simulator.reset()
            self.config.reset()
            self.selection_mode = None
            self.settings_scroll = 0
            self.notice = "Everything reset to the initial values and the original map."
            self.notice_is_error = False
        if message is not None:
            self.notice = message
            self.notice_is_error = False

    def _clear_compare_all(self) -> None:
        self.compare_all_running = False
        self.compare_all_index = 0
        self.compare_all_results = {}
        self.compare_all_paths = {}

    def _start_compare_all(self) -> None:
        self._clear_compare_all()
        self.compare_all_running = True
        self._start_next_compare_all()

    def _start_next_compare_all(self) -> None:
        while self.compare_all_index < len(COMPARE_ALGORITHMS):
            algorithm = COMPARE_ALGORITHMS[self.compare_all_index]
            started, message = self.simulator.start(
                self.config.pickup, self.config.dropoff, self._mission_parameters(algorithm),
            )
            if started:
                self.notice = f"Compare All {self.compare_all_index + 1}/3: running {algorithm}."
                self.notice_is_error = False
                return
            self.compare_all_results[algorithm] = PlannerComparison(None, None, None, None, message)
            self.compare_all_index += 1
        self._complete_compare_all()

    def _complete_compare_all(self) -> None:
        self.compare_all_running = False
        failures = [
            f"{name}: {result.error}"
            for name, result in self.compare_all_results.items()
            if result.error is not None
        ]
        if failures:
            self.notice = "Compare All finished with failures: " + "; ".join(failures)
            self.notice_is_error = True
        else:
            self.notice = "Compare All complete. All three deliveries succeeded."
            self.notice_is_error = False

    def _finish_compare_all_leg(self) -> None:
        if not self.compare_all_running:
            return
        if self.simulator.status not in ("delivered", "aborted"):
            return
        algorithm = COMPARE_ALGORITHMS[self.compare_all_index]
        self.compare_all_paths[algorithm] = tuple(self.simulator.traveled_cells)
        if self.simulator.status == "delivered":
            self.compare_all_results[algorithm] = self._measured_comparison()
        else:
            self.compare_all_results[algorithm] = PlannerComparison(
                None, None, None, None, self.simulator.message,
            )
        self.compare_all_index += 1
        self._start_next_compare_all()

    def _update_simulation(self, delta_seconds: float) -> None:
        if self.explain_active:
            # The delivery is frozen while the search is being explained.
            self._advance_explain_playback(delta_seconds)
            return
        previous_message = self.simulator.message
        self.simulator.update(delta_seconds, self._mission_parameters())
        if self.simulator.message != previous_message:
            self.notice = self.simulator.message
            self.notice_is_error = self.simulator.status == "aborted"
        self._finish_compare_all_leg()

    def _handle_click(self, position: tuple[int, int]) -> None:
        for key, rect in reversed(self.hitboxes):
            if rect.collidepoint(position):
                self.clicked_control = key
                self.click_feedback_until = pygame.time.get_ticks() + 220
                if key in ("weight", "battery", "wind_speed", "explain_seek"):
                    self.active_slider = key
                    self._set_slider(key, position[0], rect)
                else:
                    self._activate(key)
                return

        if self.selection_mode is not None:
            cell = None
            if self.map_view_rect.collidepoint(position):
                cell = screen_to_grid(
                    position, self.map_origin, self.tile_width, self.tile_height,
                    self.city.columns, self.city.rows,
                )
            self._attempt_location(cell)

    def _handle_mouse_motion(self, position: tuple[int, int]) -> None:
        if self.active_slider:
            for key, rect in self.hitboxes:
                if key == self.active_slider:
                    self._set_slider(key, position[0], rect)
                    return
        if self.map_view_rect.collidepoint(position):
            self.hovered_cell = screen_to_grid(
                position, self.map_origin, self.tile_width, self.tile_height,
                self.city.columns, self.city.rows,
            )
        else:
            self.hovered_cell = None

    def _handle_key(self, key: int) -> None:
        if key == pygame.K_ESCAPE:
            if self.selection_mode is not None:
                self.selection_mode = None
                self.notice = "Location selection cancelled."
                self.notice_is_error = False
            elif self.explain_active:
                self._exit_explain()
            return
        if not self.explain_active:
            return
        control = {
            pygame.K_LEFT: "explain_prev",
            pygame.K_RIGHT: "explain_next",
            pygame.K_SPACE: "explain_play",
            pygame.K_HOME: "explain_first",
            pygame.K_END: "explain_last",
        }.get(key)
        if control is not None:
            self._explain_control(control)

    def _handle_wheel(self, delta: int, position: tuple[int, int]) -> None:
        if self.settings_viewport.collidepoint(position):
            max_scroll = max(0, self.settings_content_height - self.settings_viewport.height)
            self.settings_scroll = int(_clamp(self.settings_scroll - delta * 32, 0, max_scroll))

    def run(self) -> None:
        running = True
        while running:
            delta_seconds = self.clock.tick(60) / 1000.0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    self.screen = pygame.display.set_mode(
                        (max(1, event.w), max(1, event.h)), pygame.RESIZABLE
                    )
                    self._draw()
                elif event.type == pygame.MOUSEWHEEL:
                    self._handle_wheel(event.y, pygame.mouse.get_pos())
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:
                        self._handle_click(event.pos)
                    elif event.button in (4, 5):
                        self._handle_wheel(1 if event.button == 4 else -1, event.pos)
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    self.active_slider = None
                elif event.type == pygame.MOUSEMOTION:
                    self._handle_mouse_motion(event.pos)
                elif event.type == pygame.KEYDOWN:
                    self._handle_key(event.key)
            self._update_simulation(delta_seconds)
            self._draw()
        pygame.quit()


def run() -> None:
    DronePlannerApp().run()
