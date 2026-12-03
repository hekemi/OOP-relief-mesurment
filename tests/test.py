from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import rasterio
from rasterio.transform import from_origin

from main import Terrain, genetic_annealing_route, route_summary, shortest_route


class TerrainLabTests(unittest.TestCase):
    def setUp(self):
        self.terrain = Terrain(
            elevations=(
                (0.0, 1.0, 2.0),
                (0.0, None, 2.0),
                (0.0, 1.0, 2.0),
            ),
            cell_width_m=2.0,
            cell_height_m=2.0,
        )

    def test_astar_avoids_nodata_and_returns_connected_route(self):
        route = shortest_route(self.terrain, (0, 0), (0, 2))
        self.assertEqual(route[0], (0, 0))
        self.assertEqual(route[-1], (0, 2))
        self.assertNotIn((1, 1), route)
        for first, second in zip(route, route[1:]):
            self.assertIn(second, self.terrain.neighbors(first))

    def test_genetic_annealing_is_reproducible_and_returns_valid_route(self):
        options = {
            "population_size": 6,
            "generations": 2,
            "annealing_steps": 4,
            "seed": 17,
        }
        route = genetic_annealing_route(self.terrain, (0, 0), (0, 2), **options)
        self.assertEqual(
            route,
            genetic_annealing_route(self.terrain, (0, 0), (0, 2), **options),
        )
        self.assertEqual(route[0], (0, 0))
        self.assertEqual(route[-1], (0, 2))
        self.assertTrue(all(self.terrain.valid(cell) for cell in route))

    def test_route_summary_reports_distance_time_grade_and_energy(self):
        summary = route_summary(self.terrain, [(0, 0), (0, 1), (0, 2)], 70)
        self.assertEqual(summary["distance_m"], 4.0)
        self.assertGreater(summary["time_seconds"], 0)
        self.assertGreater(summary["calories_kcal"], 0)
        self.assertEqual(summary["ascent_m"], 2.0)
        self.assertEqual(summary["descent_m"], 0.0)
        self.assertEqual(summary["average_grade_percent"], 50.0)
        self.assertAlmostEqual(summary["mgh_joules"], 70 * 9.80665 * 2)
        self.assertAlmostEqual(summary["mgh_kcal"], summary["mgh_joules"] / 4184)
        self.assertEqual(summary["cells_in_route"], 3)

    def test_route_summary_rejects_non_finite_body_mass(self):
        for mass in (0, float("nan"), float("inf")):
            with self.subTest(mass=mass), self.assertRaisesRegex(
                ValueError, "body_mass_kg must be positive"
            ):
                route_summary(self.terrain, [(0, 0)], mass)

    def test_unreachable_goal_is_reported(self):
        blocked = Terrain(
            elevations=((0.0, None, 0.0),),
            cell_width_m=1.0,
            cell_height_m=1.0,
        )
        with self.assertRaisesRegex(ValueError, "No traversable route"):
            shortest_route(blocked, (0, 0), (0, 2))

    def test_geotiff_loader_reads_resolution_and_nodata(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "dem.tif"
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                height=3,
                width=3,
                count=1,
                dtype="float32",
                crs="EPSG:32610",
                transform=from_origin(500000, 4100000, 2, 2),
                nodata=-9999,
            ) as dataset:
                dataset.write(
                    np.array(
                        [[0, 1, 2], [0, -9999, 2], [0, 1, 2]],
                        dtype="float32",
                    ),
                    1,
                )

            terrain = Terrain.from_geotiff(path)
            self.assertEqual(terrain.cell_width_m, 2.0)
            self.assertEqual(terrain.cell_height_m, 2.0)
            self.assertIsNone(terrain.elevations[1][1])

    def test_geotiff_loader_treats_nan_as_nodata(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "nan-dem.tif"
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                height=2,
                width=2,
                count=1,
                dtype="float32",
                crs="EPSG:32610",
                transform=from_origin(500000, 4100000, 2, 2),
            ) as dataset:
                dataset.write(np.array([[0, np.nan], [0, 0]], dtype="float32"), 1)

            terrain = Terrain.from_geotiff(path)
            self.assertIsNone(terrain.elevations[0][1])
            self.assertEqual(
                shortest_route(terrain, (0, 0), (1, 1)),
                [(0, 0), (1, 0), (1, 1)],
            )


if __name__ == "__main__":
    unittest.main()