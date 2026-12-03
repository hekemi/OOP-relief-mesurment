from io import BytesIO
import unittest
from unittest.mock import patch

from main import Terrain, create_web_app


class WebInterfaceTests(unittest.TestCase):
    def setUp(self):
        self.app = create_web_app()
        self.app.config["TESTING"] = True
        self.client = self.app.test_client()
        self.terrain = Terrain(
            elevations=((0.0, 1.0), (0.0, 1.0)),
            cell_width_m=2.0,
            cell_height_m=2.0,
        )

    def test_home_page_serves_the_route_form(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b'id="route-form"', response.data)

    def test_route_api_uploads_dem_and_returns_route_summary(self):
        with patch.object(Terrain, "from_geotiff", return_value=self.terrain):
            response = self.client.post(
                "/api/route",
                data={
                    "dem": (BytesIO(b"fake GeoTIFF"), "dem.tif"),
                    "start": "0,0",
                    "goal": "1,1",
                    "mass": "70",
                    "method": "astar",
                },
            )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["grid_shape"], [2, 2])
        self.assertEqual(payload["route"][0][:2], [0, 0])
        self.assertEqual(payload["route"][-1][:2], [1, 1])
        self.assertGreater(payload["distance_m"], 0)

    def test_route_api_supports_genetic_annealing_and_returns_metrics(self):
        with patch.object(Terrain, "from_geotiff", return_value=self.terrain):
            response = self.client.post(
                "/api/route",
                data={
                    "dem": (BytesIO(b"fake GeoTIFF"), "dem.tif"),
                    "start": "0,0",
                    "goal": "1,1",
                    "mass": "70",
                    "method": "genetic-annealing",
                    "seed": "7",
                },
            )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["method"], "genetic-annealing")
        self.assertEqual(payload["route"][0][:2], [0, 0])
        self.assertEqual(payload["route"][-1][:2], [1, 1])
        self.assertIn("average_grade_percent", payload)
        self.assertIn("mgh_joules", payload)

    def test_route_api_rejects_non_geotiff_uploads(self):
        response = self.client.post(
            "/api/route",
            data={"dem": (BytesIO(b"not a GeoTIFF"), "dem.txt")},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.get_json())

    def test_preview_api_returns_sampled_elevations_and_grid_shape(self):
        with patch.object(Terrain, "from_geotiff", return_value=self.terrain):
            response = self.client.post(
                "/api/preview",
                data={"dem": (BytesIO(b"fake GeoTIFF"), "dem.tif")},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["grid_shape"], [2, 2])
        self.assertEqual(payload["preview"], [[0.0, 1.0], [0.0, 1.0]])
        self.assertEqual(payload["min_elevation"], 0.0)
        self.assertEqual(payload["max_elevation"], 1.0)

    def test_bundled_aoraki_dem_pair_can_be_downloaded_and_previewed(self):
        download = self.client.get("/sample-dem/aoraki-1m")
        preview = self.client.post(
            "/api/preview",
            data={"sample": "aoraki-30m"},
        )

        self.assertEqual(download.status_code, 200)
        self.assertEqual(download.mimetype, "image/tiff")
        download.close()
        self.assertEqual(preview.status_code, 200)
        payload = preview.get_json()
        self.assertEqual(payload["grid_shape"], [17, 17])
        self.assertTrue(all(29 <= size <= 31 for size in payload["cell_size_m"]))
        self.assertLessEqual(len(payload["preview"]), 300)
        self.assertLessEqual(len(payload["preview"][0]), 300)

        fine_preview = self.client.post(
            "/api/preview",
            data={"sample": "aoraki-1m"},
        )
        self.assertEqual(fine_preview.status_code, 200)
        fine_payload = fine_preview.get_json()
        self.assertEqual(fine_payload["grid_shape"], [512, 512])
        self.assertEqual(fine_payload["cell_size_m"], [1.0, 1.0])

    def test_elevation_table_exports_every_cell_including_nodata(self):
        with patch.object(Terrain, "from_geotiff", return_value=self.terrain):
            response = self.client.post(
                "/api/elevation-table",
                data={"dem": (BytesIO(b"fake GeoTIFF"), "dem.tif")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "text/csv")
        rows = response.get_data(as_text=True).splitlines()
        self.assertEqual(rows[0].lstrip("\ufeff"), "row,col,elevation_m")
        self.assertEqual(len(rows), 5)


if __name__ == "__main__":
    unittest.main()
