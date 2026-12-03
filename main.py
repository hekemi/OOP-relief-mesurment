from __future__ import annotations

import argparse
import csv
import heapq
import io
import json
import math
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

Cell: TypeAlias = tuple[int, int]
# Средний радиус Земли используется для приблизительного перевода градусов в метры.
EARTH_RADIUS_M = 6_371_000.0
# В формуле Тоблера наибольшая скорость равна 6 км/ч; значение нужно для A*.
MAX_WALKING_SPEED_MPS = 6.0 / 3.6


@dataclass(frozen=True)
class Terrain:
    # None обозначает NoData: через такую ячейку нельзя прокладывать маршрут.
    elevations: tuple[tuple[float | None, ...], ...]
    cell_width_m: float
    cell_height_m: float

    def __post_init__(self) -> None:
        # Проверяем форму сетки и размеры ячейки один раз при создании модели.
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
        # Сетка восьмисвязная: доступны прямые и диагональные переходы.
        for row_step in (-1, 0, 1):
            for col_step in (-1, 0, 1):
                if row_step == col_step == 0:
                    continue
                neighbor = (row + row_step, col + col_step)
                if not self.valid(neighbor):
                    continue
                # Диагональ через угол двух недоступных ячеек запрещена:
                # иначе маршрут смог бы пересекать препятствия по диагонали.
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
        # Уклон задаётся отношением перепада высот к горизонтальной длине шага.
        grade = (end_elevation - start_elevation) / distance
        # Формула Тоблера оценивает скорость в зависимости от уклона (включая знак).
        speed_kmh = 6.0 * math.exp(-3.5 * abs(grade + 0.05))
        return 3.6 * distance / speed_kmh

    def edge_calories(self, first: Cell, second: Cell, mass_kg: float) -> float:
        # Это отдельная учебная оценка расхода энергии, не физическая величина mgh.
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
                # В географической CRS размер пикселя задан в градусах.
                # Долготный размер зависит от широты, поэтому используем центр растра.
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
                # Для проецированной CRS переводим её линейные единицы в метры.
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
    # A* находит точный минимум времени, если эвристика не завышает остаточную стоимость.
    _validate_endpoints(terrain, start, goal)
    if start == goal:
        return [start]

    # g(n) — фактически затраченное время; previous нужен для обратного восстановления пути.
    elapsed_times = {start: 0.0}
    previous: dict[Cell, Cell] = {}
    # В очереди храним (f=g+h, g, ячейка); сначала рассматриваем наименьшую оценку.
    queue = [(terrain.edge_distance_m(start, goal) / MAX_WALKING_SPEED_MPS, 0.0, start)]

    while queue:
        _, elapsed, cell = heapq.heappop(queue)
        if elapsed != elapsed_times.get(cell):
            continue
        if cell == goal:
            break
        for neighbor in terrain.neighbors(cell):
            # Стоимость ребра — время шага по расстоянию и уклону.
            candidate = elapsed + terrain.edge_time_seconds(cell, neighbor)
            if candidate < elapsed_times.get(neighbor, math.inf):
                elapsed_times[neighbor] = candidate
                previous[neighbor] = cell
                # h(n)=прямая дистанция/6 км/ч: реальный путь не короче,
                # а модель Тоблера не позволяет двигаться быстрее этой скорости.
                estimate = (
                    terrain.edge_distance_m(neighbor, goal)
                    / MAX_WALKING_SPEED_MPS
                )
                heapq.heappush(queue, (candidate + estimate, candidate, neighbor))

    if goal not in elapsed_times:
        raise ValueError("No traversable route connects start and goal")
    # Идём от финиша к старту по predecessor-ссылкам и разворачиваем список.
    route = [goal]
    while route[-1] != start:
        route.append(previous[route[-1]])
    return list(reversed(route))


def genetic_annealing_route(
    terrain: Terrain,
    start: Cell,
    goal: Cell,
    *,
    population_size: int = 12,
    generations: int = 12,
    annealing_steps: int = 20,
    seed: int | None = None,
) -> list[Cell]:
    # Гибрид: сначала генетический поиск по популяции, затем отжиг лучшего результата.
    # Гены здесь — упорядоченные промежуточные точки, а не все ячейки маршрута.
    _validate_endpoints(terrain, start, goal)
    if population_size < 4:
        raise ValueError("population_size must be at least 4")
    if generations < 0 or annealing_steps < 0:
        raise ValueError("generations and annealing_steps cannot be negative")
    if start == goal:
        return [start]

    rng = random.Random(seed)
    rows, cols = terrain.shape
    # Ограничиваем поиск областью вокруг отрезка старт—финиш, чтобы случайные точки
    # не оказывались далеко за пределами разумной области маршрутизации.
    margin = max(2, max(rows, cols) // 4)
    min_row = max(0, min(start[0], goal[0]) - margin)
    max_row = min(rows - 1, max(start[0], goal[0]) + margin)
    min_col = max(0, min(start[1], goal[1]) - margin)
    max_col = min(cols - 1, max(start[1], goal[1]) + margin)
    route_cache: dict[tuple[Cell, ...], list[Cell] | None] = {}
    fitness_cache: dict[tuple[Cell, ...], float] = {}

    def raster_line(first: Cell, second: Cell) -> list[Cell]:
        # Алгоритм Брезенхэма переводит прямой отрезок между генами в клетки сетки.
        row, col = first
        goal_row, goal_col = second
        delta_row, delta_col = abs(goal_row - row), abs(goal_col - col)
        step_row = 1 if row < goal_row else -1
        step_col = 1 if col < goal_col else -1
        error = delta_col - delta_row
        cells = [first]
        while (row, col) != second:
            doubled_error = 2 * error
            if doubled_error > -delta_row:
                error -= delta_row
                col += step_col
            if doubled_error < delta_col:
                error += delta_col
                row += step_row
            cells.append((row, col))
        return cells

    def decode(waypoints: tuple[Cell, ...]) -> list[Cell] | None:
        # Геном превращается в полный путь: соединяем контрольные точки отрезками.
        # Недопустимый сегмент получает бесконечную стоимость и не участвует в отборе.
        if waypoints not in route_cache:
            route: list[Cell] = []
            checkpoints = (start, *waypoints, goal)
            for first, second in zip(checkpoints, checkpoints[1:]):
                segment = raster_line(first, second)
                if not _is_traversable_route(terrain, segment):
                    route_cache[waypoints] = None
                    break
                route.extend(segment if not route else segment[1:])
            else:
                route_cache[waypoints] = route
        return route_cache[waypoints]

    def fitness(waypoints: tuple[Cell, ...]) -> float:
        # Целевая функция — полное время прохождения декодированного маршрута.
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

    def random_waypoint(existing: tuple[Cell, ...]) -> Cell | None:
        # Подбираем допустимую ячейку с высотой, не совпадающую с генами и концами.
        for _ in range(100):
            candidate = (
                rng.randint(min_row, max_row),
                rng.randint(min_col, max_col),
            )
            if (
                candidate not in existing
                and candidate not in (start, goal)
                and terrain.valid(candidate)
            ):
                return candidate
        return None

    def random_genome() -> tuple[Cell, ...]:
        # Начальная популяция содержит геномы с разным числом промежуточных точек.
        waypoints: list[Cell] = []
        for _ in range(rng.randint(1, 3)):
            candidate = random_waypoint(tuple(waypoints))
            if candidate is None:
                break
            waypoints.append(candidate)
        return tuple(waypoints)

    def mutate(waypoints: tuple[Cell, ...]) -> tuple[Cell, ...]:
        # Мутация меняет состав генов: добавляет, заменяет или удаляет waypoint.
        changed = list(waypoints)
        operation = rng.choice(("insert", "replace", "remove"))
        if operation == "insert" and len(changed) < 5:
            candidate = random_waypoint(tuple(changed))
            if candidate is not None:
                changed.insert(rng.randrange(len(changed) + 1), candidate)
        elif operation == "replace" and changed:
            candidate = random_waypoint(tuple(changed))
            if candidate is not None:
                changed[rng.randrange(len(changed))] = candidate
        elif operation == "remove" and changed:
            changed.pop(rng.randrange(len(changed)))
        return tuple(changed)

    # Пустой геном задаёт прямой путь и служит простым исходным кандидатом.
    population = [()] + [random_genome() for _ in range(population_size - 1)]

    for _ in range(generations):
        # Генетический этап: сохраняем двух лучших, остальных создаём скрещиванием
        # родителей из верхней половины популяции и случайной мутацией потомка.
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

    current = min(population, key=fitness)
    best = current
    # Отжиг стартует с лучшего генома после эволюции, а не с новой популяции.
    temperature = max(1.0, fitness(current) * 0.1)
    for _ in range(annealing_steps):
        candidate = mutate(current)
        difference = fitness(candidate) - fitness(current)
        # Улучшение принимается всегда; ухудшение — иногда. Вероятность exp(-Δ/T)
        # постепенно падает вместе с температурой и помогает выходить из локальных минимумов.
        if difference < 0 or rng.random() < math.exp(
            -difference / max(temperature, 1e-12)
        ):
            current = candidate
        if fitness(current) < fitness(best):
            best = current
        # Геометрическое охлаждение снижает вероятность принять худший вариант.
        temperature *= 0.95

    route = decode(best)
    if route is None:
        # Страховочный точный поиск нужен, если все генетические варианты оказались плохими.
        return shortest_route(terrain, start, goal)
    return route


def _is_traversable_route(terrain: Terrain, route: list[Cell]) -> bool:
    # Каждый соседний шаг должен быть разрешён сеткой, включая запрет срезания углов.
    return all(
        second in terrain.neighbors(first)
        for first, second in zip(route, route[1:])
    )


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
    # Суммируем положительные и отрицательные перепады отдельно по рёбрам маршрута.
    ascent = 0.0
    descent = 0.0
    absolute_elevation_change = 0.0
    maximum_grade = 0.0
    for first, second in zip(route, route[1:]):
        first_elevation = terrain.elevations[first[0]][first[1]]
        second_elevation = terrain.elevations[second[0]][second[1]]
        assert first_elevation is not None and second_elevation is not None
        elevation_change = second_elevation - first_elevation
        ascent += max(0.0, elevation_change)
        descent += max(0.0, -elevation_change)
        absolute_elevation_change += abs(elevation_change)
        edge_distance = terrain.edge_distance_m(first, second)
        maximum_grade = max(maximum_grade, abs(elevation_change / edge_distance))
    # Потенциальная энергия рассчитывается только для набора высоты: m·g·h.
    mgh_joules = body_mass_kg * 9.80665 * ascent
    average_grade = absolute_elevation_change / distance * 100 if distance else 0.0
    return {
        "distance_m": distance,
        "time_seconds": elapsed,
        "calories_kcal": calories,
        "ascent_m": ascent,
        "descent_m": descent,
        "average_grade_percent": average_grade,
        "maximum_grade_percent": maximum_grade * 100,
        "mgh_joules": mgh_joules,
        "mgh_kcal": mgh_joules / 4184.0,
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
    data_directory = Path(__file__).parent / "data"
    sample_dems = {
        "aoraki-30m": data_directory / "aoraki_srtmgl1_30m.tif",
        "aoraki-1m": data_directory / "aoraki_linz_1m.tif",
        "elbrus-30m": data_directory / "elbrus_srtmgl1.tif",
    }

    def load_terrain(uploaded_file, sample_name: str) -> Terrain:
        if sample_name:
            sample_path = sample_dems.get(sample_name)
            if sample_path is None:
                raise ValueError("Выберите допустимую демонстрационную ЦМР.")
            if not sample_path.is_file():
                raise ValueError(f"Демонстрационная ЦМР {sample_name} не найдена.")
            return Terrain.from_geotiff(sample_path)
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

    @app.get("/sample-dem/<sample_name>")
    def download_sample_dem(sample_name: str):
        sample_path = sample_dems.get(sample_name)
        if sample_path is None or not sample_path.is_file():
            return jsonify(error="Демонстрационная ЦМР не найдена."), 404
        return send_file(sample_path, as_attachment=True)

    @app.errorhandler(413)
    def request_too_large(_):
        return jsonify(error="Размер GeoTIFF превышает ограничение 256 МБ."), 413

    @app.post("/api/preview")
    def preview_terrain():
        try:
            terrain = load_terrain(
                request.files.get("dem"),
                request.form.get("sample", ""),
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
            cell_size_m=[terrain.cell_height_m, terrain.cell_width_m],
            preview=preview,
            min_elevation=min(elevations),
            max_elevation=max(elevations),
        )

    @app.post("/api/elevation-table")
    def download_elevation_table():
        try:
            terrain = load_terrain(
                request.files.get("dem"),
                request.form.get("sample", ""),
            )
        except (OSError, ValueError, RuntimeError) as error:
            return jsonify(error=str(error)), 400

        output = io.StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow(("row", "col", "elevation_m"))
        for row, values in enumerate(terrain.elevations):
            for col, elevation in enumerate(values):
                writer.writerow((row, col, "" if elevation is None else elevation))
        filename = f"{request.form.get('sample') or 'uploaded-dem'}-elevations.csv"
        return send_file(
            io.BytesIO(output.getvalue().encode("utf-8-sig")),
            mimetype="text/csv",
            as_attachment=True,
            download_name=filename,
        )

    @app.post("/api/route")
    def calculate_route():
        try:
            start = _parse_cell(request.form.get("start", ""))
            goal = _parse_cell(request.form.get("goal", ""))
            mass = float(request.form.get("mass", ""))
            method = request.form.get("method", "astar")
            seed_text = request.form.get("seed", "").strip()
            seed = int(seed_text) if seed_text else None
            if method not in ("astar", "genetic-annealing"):
                raise ValueError("Выберите допустимый алгоритм поиска.")
        except (ValueError, argparse.ArgumentTypeError) as error:
            return jsonify(error=str(error)), 400

        try:
            terrain = load_terrain(
                request.files.get("dem"),
                request.form.get("sample", ""),
            )
            if method == "astar":
                route = shortest_route(terrain, start, goal)
            else:
                route = genetic_annealing_route(
                    terrain, start, goal, seed=seed
                )
            summary = route_summary(terrain, route, mass)
        except (OSError, ValueError, RuntimeError) as error:
            return jsonify(error=str(error)), 400

        route_points = []
        for index, (row, col) in enumerate(route):
            elevation = terrain.elevations[row][col]
            assert elevation is not None
            grade = None
            if index < len(route) - 1:
                next_cell = route[index + 1]
                next_elevation = terrain.elevations[next_cell[0]][next_cell[1]]
                assert next_elevation is not None
                grade = (
                    (next_elevation - elevation)
                    / terrain.edge_distance_m((row, col), next_cell)
                    * 100
                )
            route_points.append([row, col, elevation, grade])

        return jsonify(
            method=method,
            grid_shape=terrain.shape,
            start=start,
            goal=goal,
            route=route_points,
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
    parser = argparse.ArgumentParser(
        description="Поиск маршрутов по цифровой модели рельефа"
    )
    parser.add_argument("dem", type=Path, nargs="?", help="OpenTopography GeoTIFF digital elevation model")
    parser.add_argument("--web", action="store_true", help="Launch the web interface")
    parser.add_argument("--host", default="127.0.0.1", help="Web server address")
    parser.add_argument("--port", type=int, default=8000, help="Web server port")
    parser.add_argument("--start", type=_parse_cell, help="Start grid cell: row,col")
    parser.add_argument("--goal", type=_parse_cell, help="Goal grid cell: row,col")
    parser.add_argument(
        "--method",
        choices=("astar", "genetic-annealing"),
        default="astar",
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
                writer.writerow(("row", "col", "elevation_m", "grade_percent"))
                for index, (row, col) in enumerate(route):
                    grade = ""
                    if index < len(route) - 1:
                        next_cell = route[index + 1]
                        first_elevation = terrain.elevations[row][col]
                        next_elevation = terrain.elevations[next_cell[0]][next_cell[1]]
                        assert first_elevation is not None and next_elevation is not None
                        grade = (
                            (next_elevation - first_elevation)
                            / terrain.edge_distance_m((row, col), next_cell)
                            * 100
                        )
                    writer.writerow((row, col, terrain.elevations[row][col], grade))
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())