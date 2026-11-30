import unittest

from terrain_lab import Terrain, genetic_annealing_route, route_summary, shortest_route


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

    def test_dijkstra_avoids_nodata_and_returns_connected_route(self):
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

    def test_route_summary_reports_distance_time_and_calories(self):
        summary = route_summary(self.terrain, [(0, 0), (0, 1), (0, 2)], 70)
        self.assertEqual(summary["distance_m"], 4.0)
        self.assertGreater(summary["time_seconds"], 0)
        self.assertGreater(summary["calories_kcal"], 0)
        self.assertEqual(summary["cells_in_route"], 3)

    def test_unreachable_goal_is_reported(self):
        blocked = Terrain(
            elevations=((0.0, None, 0.0),),
            cell_width_m=1.0,
            cell_height_m=1.0,
        )
        with self.assertRaisesRegex(ValueError, "No traversable route"):
            shortest_route(blocked, (0, 0), (0, 2))


if __name__ == "__main__":
    unittest.main()
