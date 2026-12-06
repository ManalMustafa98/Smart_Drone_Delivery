"""Grid and map-projection helpers for the city environment."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, floor, radians, sin
from random import Random
from typing import TypeAlias

Cell: TypeAlias = tuple[int, int]
Point: TypeAlias = tuple[float, float]


@dataclass(frozen=True)
class Building:
    col: int
    row: int
    width: int
    depth: int
    height: int
    color: tuple[int, int, int]
    kind: str = "office"

    def cells(self) -> set[Cell]:
        return {
            (col, row)
            for col in range(self.col, self.col + self.width)
            for row in range(self.row, self.row + self.depth)
        }


@dataclass(frozen=True)
class RestrictedZone:
    col: int
    row: int
    width: int
    depth: int

    def cells(self) -> set[Cell]:
        return {
            (col, row)
            for col in range(self.col, self.col + self.width)
            for row in range(self.row, self.row + self.depth)
        }


class CityGrid:
    """A neighborhood grid with open roads and selectable public cells.

    With no seed the original hand-made layout is used. With a seed, the
    buildings and the no-fly zone are placed at random inside the city blocks
    between the (fixed) roads; every layout keeps all open cells connected.
    """

    def __init__(self, seed: int | None = None) -> None:
        self.columns = 16
        self.rows = 14
        self.seed = seed
        self.road_rows = frozenset((4, 9))
        self.road_columns = frozenset((5, 10))
        if seed is not None:
            layout = _random_layout(self, Random(seed))
            if layout is not None:
                self.buildings, self.restricted_zones = layout
                self.trees: tuple[Cell, ...] = ()
                self.green_spaces = frozenset()
                self._index_cells()
                return
            self.seed = None  # Fall back to the original layout.
        self._default_layout()
        self._index_cells()

    def _default_layout(self) -> None:
        self.buildings = (
            Building(1, 0, 2, 2, 49, (166, 174, 169), "home"),
            Building(6, 0, 2, 2, 78, (160, 173, 179)),
            Building(12, 1, 3, 2, 37, (165, 169, 163), "warehouse"),
            Building(1, 5, 2, 2, 61, (158, 171, 173)),
            Building(6, 5, 2, 2, 54, (169, 177, 174)),
            Building(12, 5, 3, 3, 36, (158, 166, 160), "warehouse"),
            Building(1, 10, 2, 2, 46, (166, 174, 169), "home"),
            Building(6, 10, 2, 2, 67, (151, 165, 171)),
            Building(12, 10, 3, 2, 39, (165, 169, 163), "warehouse"),
            Building(0, 6, 1, 1, 28, (153, 167, 162), "house"),
            Building(4, 6, 1, 1, 27, (177, 174, 163), "house"),
            Building(8, 12, 1, 1, 28, (174, 175, 166), "house"),
            Building(15, 12, 1, 1, 31, (153, 167, 162), "house"),
        )
        self.restricted_zones = (RestrictedZone(8, 5, 2, 2),)
        self.trees: tuple[Cell, ...] = (
            (0, 0), (3, 0), (8, 3), (11, 3),
            (0, 7), (3, 6), (9, 8), (15, 8),
            (0, 11), (4, 11), (3, 3), (13, 3),
        )
        self.green_spaces = frozenset(
            self.trees
            + ((1, 3), (2, 6), (4, 8), (7, 3), (11, 8), (14, 8), (2, 11), (14, 12))
        )

    def _index_cells(self) -> None:
        self._building_cells = set().union(*(building.cells() for building in self.buildings))
        self._restricted_cells = set().union(
            *(zone.cells() for zone in self.restricted_zones)
        )

    def in_bounds(self, cell: Cell) -> bool:
        col, row = cell
        return 0 <= col < self.columns and 0 <= row < self.rows

    def is_building(self, cell: Cell) -> bool:
        return cell in self._building_cells

    def is_restricted(self, cell: Cell) -> bool:
        return cell in self._restricted_cells

    def is_road(self, cell: Cell) -> bool:
        col, row = cell
        return row in self.road_rows or col in self.road_columns

    def is_walkable(self, cell: Cell) -> bool:
        return (
            self.in_bounds(cell)
            and cell not in self._building_cells
            and cell not in self._restricted_cells
        )

    def location_error(self, cell: Cell | None) -> str | None:
        if cell is None or not self.in_bounds(cell):
            return "Choose a location inside the city map."
        if self.is_building(cell):
            return "That cell is occupied by a building. Choose an open cell or road."
        if self.is_restricted(cell):
            return "That cell is inside a no-fly zone. Choose another location."
        return None


DEPOT_CELL: Cell = (0, 0)
_BLOCK_COLUMNS = ((0, 4), (6, 9), (11, 15))
_BLOCK_ROWS = ((0, 3), (5, 8), (10, 13))
_BUILDING_COLOR = (160, 170, 172)


def _random_layout(
    city: CityGrid, rng: Random, attempts: int = 300,
) -> tuple[tuple[Building, ...], tuple[RestrictedZone, ...]] | None:
    """Place buildings and one no-fly zone at random inside the city blocks.

    Buildings keep a one-cell gap from each other so streets between them stay
    open, the depot cell stays free, and the layout is only accepted when
    every open cell can be reached from the depot.
    """
    blocks = [
        (col_range, row_range)
        for row_range in _BLOCK_ROWS
        for col_range in _BLOCK_COLUMNS
    ]
    for _ in range(attempts):
        occupied: set[Cell] = set()
        buildings: list[Building] = []

        def fits(col: int, row: int, width: int, depth: int, bounds) -> bool:
            (c0, c1), (r0, r1) = bounds
            if col < c0 or row < r0 or col + width - 1 > c1 or row + depth - 1 > r1:
                return False
            footprint = {
                (c, r) for c in range(col, col + width) for r in range(row, row + depth)
            }
            if DEPOT_CELL in footprint:
                return False
            halo = {
                (c + dc, r + dr) for c, r in footprint
                for dc in (-1, 0, 1) for dr in (-1, 0, 1)
            }
            return not (halo & occupied)

        def place(bounds, width: int, depth: int) -> tuple[int, int] | None:
            (c0, c1), (r0, r1) = bounds
            options = [
                (col, row)
                for col in range(c0, c1 + 1) for row in range(r0, r1 + 1)
                if fits(col, row, width, depth, bounds)
            ]
            return rng.choice(options) if options else None

        zone_block = rng.choice(blocks)
        zone_spot = place(zone_block, 2, 2)
        if zone_spot is None:
            continue
        zone = RestrictedZone(zone_spot[0], zone_spot[1], 2, 2)
        occupied |= zone.cells()

        for bounds in blocks:
            for _ in range(rng.choice((1, 2, 2, 3))):
                (c0, c1), (r0, r1) = bounds
                width = rng.randint(1, min(3, c1 - c0 + 1))
                depth = rng.randint(1, min(3, r1 - r0 + 1))
                spot = place(bounds, width, depth)
                if spot is None:
                    continue
                area = width * depth
                kind = "house" if area == 1 else "warehouse" if area >= 6 else rng.choice(("office", "home"))
                building = Building(
                    spot[0], spot[1], width, depth, rng.randint(25, 80), _BUILDING_COLOR, kind,
                )
                buildings.append(building)
                occupied |= building.cells()

        if len(buildings) < 8:
            continue
        blocked = occupied
        open_cells = {
            (c, r) for c in range(city.columns) for r in range(city.rows)
            if (c, r) not in blocked
        }
        reached = {DEPOT_CELL}
        frontier = [DEPOT_CELL]
        while frontier:
            col, row = frontier.pop()
            for neighbor in ((col + 1, row), (col - 1, row), (col, row + 1), (col, row - 1)):
                if neighbor in open_cells and neighbor not in reached:
                    reached.add(neighbor)
                    frontier.append(neighbor)
        if reached == open_cells:
            return tuple(buildings), (zone,)
    return None


def project_grid_cell(
    cell: tuple[float, float],
    origin: Point,
    tile_width: float,
    tile_height: float,
    rotation_degrees: float = 0.0,
) -> Point:
    """Project the center of a grid cell onto the top-down screen plane."""
    col, row = cell
    return _project_grid_point(
        col, row, origin, tile_width, tile_height, rotation_degrees
    )


def project_grid_vertex(
    col: float,
    row: float,
    origin: Point,
    tile_width: float,
    tile_height: float,
    rotation_degrees: float = 0.0,
) -> Point:
    """Project a grid corner, where half-integer coordinates are cell boundaries."""
    return _project_grid_point(
        col, row, origin, tile_width, tile_height, rotation_degrees
    )


def _project_grid_point(
    col: float,
    row: float,
    origin: Point,
    tile_width: float,
    tile_height: float,
    rotation_degrees: float,
) -> Point:
    angle = radians(rotation_degrees)
    cosine = cos(angle)
    sine = sin(angle)
    screen_x = col * tile_width
    screen_y = row * tile_height
    return (
        origin[0] + screen_x * cosine - screen_y * sine,
        origin[1] + screen_x * sine + screen_y * cosine,
    )


def screen_to_grid(
    point: Point, origin: Point, tile_width: float, tile_height: float,
    columns: int, rows: int, rotation_degrees: float = 0.0,
) -> Cell | None:
    """Return the cell whose projected square contains point, or None."""
    if tile_width <= 0 or tile_height <= 0:
        return None

    screen_x = point[0] - origin[0]
    screen_y = point[1] - origin[1]
    angle = radians(rotation_degrees)
    unrotated_x = screen_x * cos(angle) + screen_y * sin(angle)
    unrotated_y = -screen_x * sin(angle) + screen_y * cos(angle)
    col = floor(unrotated_x / tile_width + 0.5)
    row = floor(unrotated_y / tile_height + 0.5)
    if not (0 <= col < columns and 0 <= row < rows):
        return None
    return col, row
