import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pandas as pd

import app
import data_intake
from core import api_client


class SocrataLoadingTests(unittest.TestCase):
    def test_live_request_orders_each_page(self):
        client = Mock()
        client.get.side_effect = [[{"time": "2024-01-02"}], [{"time": "2024-01-01"}]]
        with patch.object(api_client, "_build_client", return_value=client):
            frame = api_client.load_data(use_cache=False, prefer_live=True, page_size=1, limit=2)

        self.assertEqual(len(frame), 2)
        self.assertEqual(frame.attrs["source"], "live")
        self.assertEqual(client.get.call_args_list[0].kwargs, {"limit": 1, "offset": 0, "order": "time DESC"})
        self.assertEqual(client.get.call_args_list[1].kwargs, {"limit": 1, "offset": 1, "order": "time DESC"})

    def test_unordered_request_remains_supported(self):
        client = Mock()
        client.get.return_value = []
        with patch.object(api_client, "_build_client", return_value=client):
            self.assertEqual(api_client.fetch_rows(), [])
        self.assertNotIn("order", client.get.call_args.kwargs)

    def test_live_failure_uses_existing_cache(self):
        with TemporaryDirectory() as directory:
            cache_path = Path(directory) / "cache.csv"
            pd.DataFrame([{"time": "2024-01-01"}]).to_csv(cache_path, index=False)
            with patch.object(api_client, "fetch_dataframe", side_effect=RuntimeError("offline")):
                frame = api_client.load_data(cache_path=cache_path, prefer_live=True)
        self.assertEqual(frame.attrs["source"], "cache-fallback")
        self.assertEqual(frame.attrs["source_warning"], "offline")
        self.assertEqual(len(frame), 1)


class WorkspaceAirDataTests(unittest.TestCase):
    def setUp(self):
        self.state = [
            patch.object(app, "PREPARED", app._empty_prepared_data()),
            patch.object(app, "AIR_DATA_LOAD_ERROR", None),
            patch.object(app, "MAP_CENTER", dict(app.DEFAULT_MAP_CENTER)),
            patch.object(app, "WORKSPACE_BBOX", app.WORKSPACE_BBOX),
        ]
        for state in self.state:
            state.start()
        app.get_aggregated.cache_clear()
        self.client = app.app.test_client()

    def tearDown(self):
        app.get_aggregated.cache_clear()
        for state in reversed(self.state):
            state.stop()

    @staticmethod
    def prepared_data():
        rows = pd.DataFrame({
            "sensor_name": ["one", "two"],
            "time": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "latitude": [41.8, 41.9],
            "longitude": [-87.6, -87.7],
            "aqi_value": [1.0, 2.0],
            "other_metric": [float("nan"), 3.0],
        })
        return data_intake.PreparedData(
            time_series=rows,
            sensor_catalog=rows[["sensor_name", "latitude", "longitude"]].copy(),
            source="live",
        )

    def test_load_failure_is_not_reported_as_coverage(self):
        with patch.object(data_intake, "get_prepared_data", side_effect=RuntimeError("test failure")) as loader:
            response = self.client.get("/workspace?format=json")
        body = response.get_json()
        self.assertEqual(loader.call_count, 1)
        self.assertIn("could not be loaded", body["message"])
        self.assertEqual(body["workspace_payload"]["report"]["data_status"]["warning"], "test failure")

    def test_empty_data_has_distinct_message(self):
        with patch.object(data_intake, "get_prepared_data", return_value=app._empty_prepared_data()):
            response = self.client.get("/workspace?format=json")
        self.assertIn("No usable air-quality observations", response.get_json()["message"])

    def test_coverage_fallback_can_be_changed_and_recovers(self):
        with patch.object(data_intake, "get_prepared_data", return_value=self.prepared_data()):
            response = self.client.get("/workspace?bin=12h&coverage=0.75")
            self.assertIn(b"No time bins meet the current coverage threshold", response.data)
            self.assertIn(b"Apply filters", response.data)
            self.assertIn(b'name="aq_metric"', response.data)
            recovered = self.client.get("/workspace?format=json&bin=12h&coverage=0")
        self.assertIsNone(recovered.get_json().get("message"))
        self.assertEqual(len(recovered.get_json()["time_options"]), 2)

    def test_missing_metric_values_do_not_count_toward_coverage(self):
        app.PREPARED = self.prepared_data()
        options = app._time_options("12h", 0, "other_metric")
        self.assertEqual([option["value"] for option in options], ["2024-01-02T00:00:00"])


if __name__ == "__main__":
    unittest.main()
