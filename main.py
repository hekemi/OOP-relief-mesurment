from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

Cell: TypeAlias = tuple[int, int]
EARTH_RADIUS_M = 6_371_000.0


@dataclass(frozen=True)
class Terrain:
    elevations: tuple[tuple[float | None, ...], ...]
    cell_width_m: float
    cell_height_m: float

    def __post_init__(self) -> None:
        if not self.elevations or not self.elevations[0]:
            raise ValueError("The elevation grid cannot be empty")
        width = len(self.elevations[0])
        if any(len(row) != width for row in self.elevations):
            raise ValueError("All rows in the elevation grid must have equal width")
        if (
            not math.isfinite(self.cell_width_m)
            or not math.isfinite(self.cell_height_m)
            or self.cell_width_m <= 0
            or self.cell_height_m <= 0
        ):
            raise ValueError("Grid cell dimensions must be positive")
        if any(
            value is not None and not math.isfinite(value)
            for row in self.elevations
            for value in row
        ):
            raise ValueError("Elevation values must be finite or None")

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.elevations), len(self.elevations[0])

    def valid(self, cell: Cell) -> bool:
        row, col = cell
        rows, cols = self.shape
        return (
            0 <= row < rows
            and 0 <= col < cols
            and self.elevations[row][col] is not None
        )

    def neighbors(self, cell: Cell) -> list[Cell]:
        row, col = cell
        result = []
        for row_step in (-1, 0, 1):
            for col_step in (-1, 0, 1):
                if row_step == col_step == 0:
                    continue
                neighbor = (row + row_step, col + col_step)
                if not self.valid(neighbor):
                    continue
                if row_step and col_step:
                    if not self.valid((row + row_step, col)) or not self.valid(
                        (row, col + col_step)
                    ):
                        continue
                result.append(neighbor)
        return result

    def edge_distance_m(self, first: Cell, second: Cell) -> float:
        row_delta = (second[0] - first[0]) * self.cell_height_m
        col_delta = (second[1] - first[1]) * self.cell_width_m
        return math.hypot(row_delta, col_delta)

    def edge_time_seconds(self, first: Cell, second: Cell) -> float:
        distance = self.edge_distance_m(first, second)
        start_elevation = self.elevations[first[0]][first[1]]
        end_elevation = self.elevations[second[0]][second[1]]
        assert start_elevation is not None and end_elevation is not None
        grade = (end_elevation - start_elevation) / distance
        speed_kmh = 6.0 * math.exp(-3.5 * abs(grade + 0.05))
        return 3.6 * distance / speed_kmh

    def edge_calories(self, first: Cell, second: Cell, mass_kg: float) -> float:
        distance_km = self.edge_distance_m(first, second) / 1000.0
        start_elevation = self.elevations[first[0]][first[1]]
        end_elevation = self.elevations[second[0]][second[1]]
        assert start_elevation is not None and end_elevation is not None
        ascent_m = max(0.0, end_elevation - start_elevation)
        return (
            distance_km * 55.0 * mass_kg / 70.0
            + ascent_m * 0.00936 * mass_kg
        )

    @classmethod
    def from_geotiff(cls, path: str | Path) -> "Terrain":
        try:
            import rasterio
        except ImportError as error:
            raise RuntimeError(
                "GeoTIFF input requires rasterio; install it with "
                "'python -m pip install -r requirements.txt'"
            ) from error

        with rasterio.open(path) as dataset:
            transform = dataset.transform
            if not dataset.crs:
                raise ValueError("The GeoTIFF must define a coordinate reference system")
            if not math.isclose(transform.b, 0.0) or not math.isclose(
                transform.d, 0.0
            ):
                raise ValueError("Rotated GeoTIFF grids are not supported")

            if dataset.crs.is_geographic:
                center_latitude = transform.f + transform.e * dataset.height / 2
                cell_height_m = abs(transform.e) * math.pi / 180 * EARTH_RADIUS_M
                cell_width_m = (
                    abs(transform.a)
                    * math.pi
                    / 180
                    * EARTH_RADIUS_M
                    * abs(math.cos(math.radians(center_latitude)))
                )
            else:
                try:
                    unit_to_m = dataset.crs.linear_units_factor[1]
                except (AttributeError, IndexError, TypeError) as error:
                    raise ValueError(
                        "The GeoTIFF CRS must define horizontal linear units"
                    ) from error
                cell_width_m = abs(transform.a) * unit_to_m
                cell_height_m = abs(transform.e) * unit_to_m

            masked = dataset.read(1, masked=True)
            mask = masked.mask

            def is_nodata(row: int, col: int) -> bool:
                if getattr(mask, "ndim", 0) == 0:
                    return bool(mask)
                return bool(mask[row, col])

            def elevation_at(row: int, col: int) -> float | None:
                if is_nodata(row, col):
                    return None
                value = float(masked[row, col])
                return value if math.isfinite(value) else None

            elevations = tuple(
                tuple(
                    elevation_at(row, col)
                    for col in range(dataset.width)
                )
                for row in range(dataset.height)
            )
        return cls(elevations, cell_width_m, cell_height_m)


def shortest_route(terrain: Terrain, start: Cell, goal: Cell) -> list[Cell]:
    """Use Dijkstra's algorithm to find the minimum-time route."""
    _validate_endpoints(terrain, start, goal)
    distances = {start: 0.0}
    previous: dict[Cell, Cell] = {}
    queue = [(0.0, start)]

    while queue:
        elapsed, cell = heapq.heappop(queue)
        if elapsed != distances.get(cell):
            continue
        if cell == goal:
            break
        for neighbor in terrain.neighbors(cell):
            candidate = elapsed + terrain.edge_time_seconds(cell, neighbor)
            if candidate < distances.get(neighbor, math.inf):
                distances[neighbor] = candidate
                previous[neighbor] = cell
                heapq.heappush(queue, (candidate, neighbor))

    if goal not in distances:
        raise ValueError("No traversable route connects start and goal")
    route = [goal]
    while route[-1] != start:
        route.append(previous[route[-1]])
    return list(reversed(route))


def genetic_annealing_route(
    terrain: Terrain,
    start: Cell,
    goal: Cell,
    *,
    population_size: int = 20,
    generations: int = 30,
    annealing_steps: int = 50,
    seed: int | None = None,
) -> list[Cell]:
    """Optimize routes with waypoint-based genetic search and annealing."""
    _validate_endpoints(terrain, start, goal)
    if population_size < 4:
        raise ValueError("population_size must be at least 4")
    if generations < 0 or annealing_steps < 0:
        raise ValueError("generations and annealing_steps cannot be negative")

    rng = random.Random(seed)
    passable = [
        (row, col)
        for row in range(terrain.shape[0])
        for col in range(terrain.shape[1])
        if terrain.valid((row, col)) and (row, col) not in (start, goal)
    ]
    route_cache: dict[tuple[Cell, ...], list[Cell] | None] = {}
    fitness_cache: dict[tuple[Cell, ...], float] = {}

    def decode(waypoints: tuple[Cell, ...]) -> list[Cell] | None:
        if waypoints not in route_cache:
            cells = (start, *waypoints, goal)
            route: list[Cell] = []
            try:
                for first, second in zip(cells, cells[1:]):
                    segment = shortest_route(terrain, first, second)
                    route.extend(segment if not route else segment[1:])
            except ValueError:
                route_cache[waypoints] = None
            else:
                route_cache[waypoints] = route
        return route_cache[waypoints]

    def fitness(waypoints: tuple[Cell, ...]) -> float:
        if waypoints not in fitness_cache:
            route = decode(waypoints)
            fitness_cache[waypoints] = (
                math.inf
                if route is None
                else sum(
                    terrain.edge_time_seconds(first, second)
                    for first, second in zip(route, route[1:])
                )
            )
        return fitness_cache[waypoints]

    def random_genome() -> tuple[Cell, ...]:
        if not passable:
            return ()
        count = rng.randint(1, min(4, len(passable)))
        return tuple(rng.sample(passable, count))

    def mutate(genome: tuple[Cell, ...]) -> tuple[Cell, ...]:
        changed = list(genome)
        operation = rng.choice(("insert", "replace", "remove"))
        available = [cell for cell in passable if cell not in changed]
        if operation == "insert" and available and len(changed) < 6:
            changed.insert(rng.randrange(len(changed) + 1), rng.choice(available))
        elif operation == "replace" and changed and available:
            changed[rng.randrange(len(changed))] = rng.choice(available)
        elif operation == "remove" and changed:
            changed.pop(rng.randrange(len(changed)))
        return tuple(changed)

    population = [random_genome() for _ in range(population_size)]

    def best_genome(genomes: list[tuple[Cell, ...]]) -> tuple[Cell, ...]:
        return min(genomes, key=fitness)

    for _ in range(generations):
        population.sort(key=fitness)
        next_population = population[:2]
        while len(next_population) < population_size:
            parents = rng.sample(population[: max(2, population_size // 2)], 2)
            split_a = rng.randrange(len(parents[0]) + 1)
            split_b = rng.randrange(len(parents[1]) + 1)
            child = parents[0][:split_a] + parents[1][split_b:]
            if rng.random() < 0.8:
                child = mutate(child)
            next_population.append(child)
        population = next_population

    current = best_genome(population)
    best = current
    temperature = max(1.0, fitness(current) * 0.1)
    for step in range(annealing_steps):
        candidate = mutate(current)
        difference = fitness(candidate) - fitness(current)
        if difference < 0 or rng.random() < math.exp(
            -difference / max(temperature, 1e-12)
        ):
            current = candidate
        if fitness(current) < fitness(best):
            best = current
        temperature *= 0.95

    route = decode(best)
    if route is None:
        return shortest_route(terrain, start, goal)
    return route


def route_summary(
    terrain: Terrain, route: list[Cell], body_mass_kg: float
) -> dict[str, float | int]:
    if not math.isfinite(body_mass_kg) or body_mass_kg <= 0:
        raise ValueError("body_mass_kg must be positive")
    elapsed = sum(
        terrain.edge_time_seconds(first, second)
        for first, second in zip(route, route[1:])
    )
    calories = sum(
        terrain.edge_calories(first, second, body_mass_kg)
        for first, second in zip(route, route[1:])
    )
    distance = sum(
        terrain.edge_distance_m(first, second) for first, second in zip(route, route[1:])
    )
    return {
        "distance_m": distance,
        "time_seconds": elapsed,
        "calories_kcal": calories,
        "cells_in_route": len(route),
    }


def create_web_app():
    try:
        from flask import Flask, jsonify, render_template, request, send_file
    except ImportError as error:
        raise RuntimeError(
            "Для веб-интерфейса нужен Flask; установите зависимости командой "
            "'python -m pip install -r requirements.txt'"
        ) from error

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 256 * 1024 * 1024
    sample_dem_path = Path(__file__).parent / "data" / "elbrus_srtmgl1.tif"

    def load_terrain(uploaded_file, use_sample: bool) -> Terrain:
        if use_sample:
            if not sample_dem_path.is_file():
                raise ValueError("Пример ЦМР не найден в папке data.")
            return Terrain.from_geotiff(sample_dem_path)
        if uploaded_file is None or not uploaded_file.filename:
            raise ValueError("Выберите GeoTIFF.")
        suffix = Path(uploaded_file.filename).suffix.lower()
        if suffix not in (".tif", ".tiff"):
            raise ValueError("Поддерживаются только файлы .tif и .tiff.")

        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as file:
                temporary_path = file.name
            uploaded_file.save(temporary_path)
            return Terrain.from_geotiff(temporary_path)
        finally:
            if temporary_path is not None:
                Path(temporary_path).unlink(missing_ok=True)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/sample-dem")
    def download_sample_dem():
        if not sample_dem_path.is_file():
            return jsonify(error="Пример ЦМР не найден в папке data."), 404
        return send_file(sample_dem_path, as_attachment=True)

    @app.errorhandler(413)
    def request_too_large(_):
        return jsonify(error="Размер GeoTIFF превышает ограничение 256 МБ."), 413

    @app.post("/api/preview")
    def preview_terrain():
        try:
            terrain = load_terrain(
                request.files.get("dem"),
                request.form.get("sample") == "true",
            )
            elevations = [
                value
                for row in terrain.elevations
                for value in row
                if value is not None
            ]
            if not elevations:
                raise ValueError("В GeoTIFF нет доступных данных высот.")

            rows, cols = terrain.shape
            preview_rows = min(rows, 300)
            preview_cols = min(cols, 300)
            preview = [
                [
                    terrain.elevations[
                        round(row * (rows - 1) / max(1, preview_rows - 1))
                    ][
                        round(col * (cols - 1) / max(1, preview_cols - 1))
                    ]
                    for col in range(preview_cols)
                ]
                for row in range(preview_rows)
            ]
        except (OSError, ValueError, RuntimeError) as error:
            return jsonify(error=str(error)), 400
        return jsonify(
            grid_shape=terrain.shape,
            preview=preview,
            min_elevation=min(elevations),
            max_elevation=max(elevations),
        )

    @app.post("/api/route")
    def calculate_route():
        try:
            start = _parse_cell(request.form.get("start", ""))
            goal = _parse_cell(request.form.get("goal", ""))
            mass = float(request.form.get("mass", ""))
            method = request.form.get("method", "dijkstra")
            seed_text = request.form.get("seed", "").strip()
            seed = int(seed_text) if seed_text else None
            if method not in ("dijkstra", "genetic-annealing"):
                raise ValueError("Выберите допустимый алгоритм поиска.")
        except (ValueError, argparse.ArgumentTypeError) as error:
            return jsonify(error=str(error)), 400

        try:
            terrain = load_terrain(
                request.files.get("dem"),
                request.form.get("sample") == "true",
            )
            if method == "dijkstra":
                route = shortest_route(terrain, start, goal)
            else:
                route = genetic_annealing_route(
                    terrain, start, goal, seed=seed
                )
            summary = route_summary(terrain, route, mass)
        except (OSError, ValueError, RuntimeError) as error:
            return jsonify(error=str(error)), 400

        return jsonify(
            method=method,
            grid_shape=terrain.shape,
            start=start,
            goal=goal,
            route=[
                [row, col, terrain.elevations[row][col]]
                for row, col in route
            ],
            **summary,
        )

    return app


def launch_web(host: str = "127.0.0.1", port: int = 8000) -> int:
    app = create_web_app()
    app.run(host=host, port=port, debug=False)
    return 0


def _validate_endpoints(terrain: Terrain, start: Cell, goal: Cell) -> None:
    if not terrain.valid(start):
        raise ValueError(f"Start cell {start} is outside the grid or has no elevation")
    if not terrain.valid(goal):
        raise ValueError(f"Goal cell {goal} is outside the grid or has no elevation")


def _parse_cell(value: str) -> Cell:
    try:
        row, col = (int(part.strip()) for part in value.split(","))
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError("Use row,col (for example 10,20)") from error
    return row, col


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dem", type=Path, nargs="?", help="OpenTopography GeoTIFF digital elevation model")
    parser.add_argument("--web", action="store_true", help="Launch the web interface")
    parser.add_argument("--host", default="127.0.0.1", help="Web server address")
    parser.add_argument("--port", type=int, default=8000, help="Web server port")
    parser.add_argument("--start", type=_parse_cell, help="Start grid cell: row,col")
    parser.add_argument("--goal", type=_parse_cell, help="Goal grid cell: row,col")
    parser.add_argument(
        "--method",
        choices=("dijkstra", "genetic-annealing"),
        default="dijkstra",
    )
    parser.add_argument("--mass-kg", type=float, default=70.0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path, help="Optional CSV file for the route")
    args = parser.parse_args(argv)

    if args.web:
        try:
            return launch_web(args.host, args.port)
        except RuntimeError as error:
            parser.error(str(error))
    if args.dem is None:
        parser.error("the following argument is required: dem")
    if args.start is None:
        parser.error("the following argument is required: --start")
    if args.goal is None:
        parser.error("the following argument is required: --goal")

    try:
        terrain = Terrain.from_geotiff(args.dem)
        if args.method == "genetic-annealing":
            route = genetic_annealing_route(
                terrain, args.start, args.goal, seed=args.seed
            )
        else:
            route = shortest_route(terrain, args.start, args.goal)
        result = {
            "method": args.method,
            "grid_shape": terrain.shape,
            "start": args.start,
            "goal": args.goal,
            **route_summary(terrain, route, args.mass_kg),
        }
        print(json.dumps(result, indent=2))
        if args.output:
            with args.output.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(("row", "col", "elevation_m"))
                for row, col in route:
                    writer.writerow((row, col, terrain.elevations[row][col]))
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())