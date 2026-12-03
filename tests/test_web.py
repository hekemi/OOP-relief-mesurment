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
                    "method": "dijkstra",
                },
            )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["grid_shape"], [2, 2])
        self.assertEqual(payload["route"][0][:2], [0, 0])
        self.assertEqual(payload["route"][-1][:2], [1, 1])
        self.assertGreater(payload["distance_m"], 0)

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

    def test_bundled_elbrus_dem_can_be_downloaded_and_previewed(self):
        download = self.client.get("/sample-dem")
        preview = self.client.post(
            "/api/preview",
            data={"sample": "true"},
        )

        self.assertEqual(download.status_code, 200)
        self.assertEqual(download.mimetype, "image/tiff")
        download.close()
        self.assertEqual(preview.status_code, 200)
        payload = preview.get_json()
        self.assertEqual(payload["grid_shape"], [468, 468])
        self.assertLessEqual(len(payload["preview"]), 300)
        self.assertLessEqual(len(payload["preview"][0]), 300)


if __name__ == "__main__":
    unittest.main()
