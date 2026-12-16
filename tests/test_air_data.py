import json
import time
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

    def test_default_prefers_live_even_when_cache_exists(self):
        with TemporaryDirectory() as directory:
            cache_path = Path(directory) / "cache.csv"
            pd.DataFrame([{"time": "old"}]).to_csv(cache_path, index=False)
            with patch.object(api_client, "fetch_dataframe", return_value=pd.DataFrame([{"time": "new"}])) as fetch:
                frame = api_client.load_data(cache_path=cache_path)
        fetch.assert_called_once()
        self.assertEqual(frame.iloc[0]["time"], "new")
        self.assertEqual(frame.attrs["source"], "live")


class WorkspaceAirDataTests(unittest.TestCase):
    def setUp(self):
        self.state = [
            patch.object(app, "PREPARED", app._empty_prepared_data()),
            patch.object(app, "AIR_DATA_LOAD_ERROR", None),
            patch.object(app, "AIR_DATA_LAST_ATTEMPT", None),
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

    def use_prepared_data(self, prepared):
        app.PREPARED = prepared
        app.AIR_DATA_LAST_ATTEMPT = time.monotonic()

    def test_refreshes_after_one_hour_and_invalidates_aggregates(self):
        first = self.prepared_data()
        second = self.prepared_data()
        second.time_series.loc[1, "aqi_value"] = 42.0
        with patch.object(app, "time") as clock, \
                patch.object(data_intake, "get_prepared_data", side_effect=[first, second]) as loader:
            clock.monotonic.return_value = 100.0
            app._ensure_air_data_loaded()
            app.get_aggregated("12h")
            clock.monotonic.return_value = 3699.0
            app._ensure_air_data_loaded()
            self.assertEqual(loader.call_count, 1)
            clock.monotonic.return_value = 3700.0
            app._ensure_air_data_loaded()
            self.assertEqual(loader.call_count, 2)
            self.assertTrue(loader.call_args.kwargs["refresh"])
            self.assertFalse(loader.call_args.kwargs["fallback_to_cache"])
            self.assertEqual(app.get_aggregated("12h").iloc[-1]["aqi_value"], 42.0)

    def test_failed_refresh_keeps_last_data_with_warning_and_retries(self):
        first = self.prepared_data()
        with patch.object(app, "time") as clock, \
                patch.object(data_intake, "get_prepared_data", side_effect=[first, RuntimeError("offline"), first]) as loader:
            clock.monotonic.return_value = 100.0
            app._ensure_air_data_loaded()
            clock.monotonic.return_value = 3700.0
            with self.assertLogs(app.app.logger, level="ERROR"):
                result = app._ensure_air_data_loaded()
            self.assertIs(result, first)
            self.assertEqual(app._air_data_status()["label"], "Cached fallback")
            self.assertEqual(app._air_data_status()["warning"], "offline")
            clock.monotonic.return_value = 3999.0
            app._ensure_air_data_loaded()
            self.assertEqual(loader.call_count, 2)
            clock.monotonic.return_value = 4000.0
            app._ensure_air_data_loaded()
            self.assertEqual(loader.call_count, 3)
            self.assertEqual(app._air_data_status()["label"], "Live Socrata")

    def test_workspace_defaults_to_latest_observation(self):
        with patch.object(data_intake, "get_prepared_data", return_value=self.prepared_data()):
            response = self.client.get("/workspace?format=json&bin=12h")
        self.assertEqual(response.get_json()["selected_time"], "2024-01-02T00:00:00")

    def test_metric_range_spans_all_bins_for_selected_interval(self):
        frame = pd.DataFrame({
            "sensor_name": ["one", "one", "two", "two"],
            "time": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-01", "2024-01-02"]),
            "latitude": [41.8, 41.8, 41.9, 41.9],
            "longitude": [-87.6, -87.6, -87.7, -87.7],
            "aqi_value": [5.0, 40.0, 10.0, 80.0],
        })
        self.use_prepared_data(data_intake.PreparedData(
            time_series=frame,
            sensor_catalog=frame.drop_duplicates("sensor_name")[["sensor_name", "latitude", "longitude"]],
            source="live",
        ))

        response = self.client.get("/workspace?format=json&bin=12h&time=2024-01-01T00:00:00")
        metric_range = response.get_json()["workspace_payload"]["metric_range"]
        self.assertEqual(metric_range["min"], 5.0)
        self.assertEqual(metric_range["max"], 80.0)

    def test_refresh_endpoint_reports_live_failure(self):
        self.use_prepared_data(self.prepared_data())
        with patch.dict("os.environ", {"CRON_SECRET": "test-secret"}), \
                patch.object(data_intake, "get_prepared_data", side_effect=RuntimeError("offline")), \
                self.assertLogs(app.app.logger, level="ERROR"):
            response = self.client.post("/internal/refresh-air-data", headers={"Authorization": "Bearer test-secret"})
        self.assertEqual(response.status_code, 503)
        self.assertFalse(response.get_json()["ok"])
        self.assertEqual(app._air_data_status()["label"], "Cached fallback")

    def test_cron_get_requires_auth_and_forces_refresh(self):
        with patch.dict("os.environ", {"CRON_SECRET": "test-secret"}), \
                patch.object(data_intake, "get_prepared_data", return_value=self.prepared_data()) as loader:
            self.assertEqual(self.client.get("/internal/refresh-air-data").status_code, 401)
            response = self.client.get("/internal/refresh-air-data", headers={"Authorization": "Bearer test-secret"})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["ok"])
        self.assertTrue(loader.call_args.kwargs["refresh"])

    def test_workspace_shell_does_not_load_air_data(self):
        with patch.object(data_intake, "get_prepared_data", side_effect=AssertionError("unexpected load")) as loader:
            response = self.client.get("/workspace", query_string={
                "mode": "network", "bin": "1h", "aq_metric": "other_metric",
                "time": "2024-01-02T00:00:00", "show_all": "1",
            })
        self.assertEqual(response.status_code, 200)
        loader.assert_not_called()
        html = response.get_data(as_text=True)
        self.assertIn("Loading air-quality observations", html)
        self.assertIn('"active_aqi_view": "network"', html)
        self.assertIn('"selected_metric": "other_metric"', html)
        self.assertIn('value="2024-01-02T00:00:00"', html)
        self.assertIn('name="show_all" value="1" checked', html)
        self.assertIn("initialWorkspaceRequest", html)

    def test_deferred_request_preserves_selected_filters(self):
        with patch.object(data_intake, "get_prepared_data", return_value=self.prepared_data()) as loader:
            self.client.get("/workspace?bin=12h&aq_metric=other_metric")
            loader.assert_not_called()
            response = self.client.get("/workspace?format=json&bin=12h&aq_metric=other_metric&time=2024-01-02T00:00:00")
        loader.assert_called_once()
        body = response.get_json()
        self.assertIsNone(body["message"])
        self.assertEqual(body["selected_time"], "2024-01-02T00:00:00")
        self.assertEqual(body["workspace_payload"]["air_config"]["selected_metric"], "other_metric")

    def test_network_with_inactive_sensors_returns_valid_json(self):
        self.use_prepared_data(self.prepared_data())
        response = self.client.get("/workspace?format=json&mode=network&show_all=1&bin=12h")

        def reject_nonfinite(value):
            raise ValueError(f"Invalid JSON number: {value}")

        body = json.loads(response.get_data(as_text=True), parse_constant=reject_nonfinite)
        nodes = body["workspace_payload"]["network_overlay"]["nodes"]
        self.assertEqual(len(nodes), 2)
        self.assertIsNone(next(node for node in nodes if not node["is_observing"])["aqi_value"])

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

    def test_navigation_includes_bins_below_coverage(self):
        with patch.object(data_intake, "get_prepared_data", return_value=self.prepared_data()):
            response = self.client.get("/workspace?bin=12h&coverage=0.75")
            result = self.client.get("/workspace?format=json&bin=12h&coverage=0.75")
        self.assertIn(b'id="time-previous"', response.data)
        self.assertIn(b'id="time-next"', response.data)
        self.assertIn(b'id="zoom-in"', response.data)
        self.assertIn(b'id="zoom-out"', response.data)
        self.assertNotIn(b"<header>", response.data)
        self.assertIn(b'class="workspace-shell details-open"', response.data)
        self.assertIn(b'aria-expanded="true" aria-controls="overlay-panel">Hide details', response.data)
        html = response.data.decode()
        self.assertLess(html.index('id="workspace-map"'), html.index('id="overlay-panel"'))
        self.assertLess(html.index('id="overlay-panel"'), html.index('id="weather-section"'))
        self.assertIn('id="weather-section" hidden', html)
        self.assertIsNone(result.get_json().get("message"))
        self.assertEqual(len(result.get_json()["time_options"]), 2)
        self.assertIn("Warning: coverage below threshold", result.get_json()["workspace_payload"]["uptime_stats"])

    def test_missing_metric_values_do_not_count_toward_coverage(self):
        self.use_prepared_data(self.prepared_data())
        options = app._time_options("12h", 0, "other_metric")
        self.assertEqual([option["value"] for option in options], ["2024-01-02T00:00:00"])

    def test_variance_includes_endpoints_and_four_intermediate_bins(self):
        rows = []
        for hour in range(6):
            for name, value in [("one", hour), ("two", hour + 2)]:
                if hour == 2 and name == "two":
                    continue
                rows.append({
                    "sensor_name": name, "time": pd.Timestamp("2024-01-01") + pd.Timedelta(hours=hour),
                    "latitude": 41.8, "longitude": -87.6, "aqi_value": float(value),
                })
        frame = pd.DataFrame(rows)
        self.use_prepared_data(data_intake.PreparedData(
            time_series=frame,
            sensor_catalog=frame.drop_duplicates("sensor_name")[["sensor_name", "latitude", "longitude"]],
        ))
        response = self.client.get("/workspace/variance", query_string={
            "bin": "1h", "aq_metric": "aqi_value",
            "start": "2024-01-01T05:00:00", "end": "2024-01-01T00:00:00", "coverage": "1",
        })
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertEqual(result["start"], "2024-01-01T00:00:00")
        self.assertEqual(result["end"], "2024-01-01T05:00:00")
        self.assertEqual(len(result["points"]), 6)
        self.assertEqual([p["variance"] for p in result["points"]], [1, 1, 0, 1, 1, 1])
        self.assertEqual([p["sensor_count"] for p in result["points"]], [2, 2, 1, 2, 2, 2])

    def test_variance_rejects_invalid_endpoints_and_filters(self):
        self.use_prepared_data(self.prepared_data())
        for query in (
            {"bin": "bad"},
            {"bin": "12h", "aq_metric": "bad"},
            {"bin": "12h", "start": "not a time", "end": "2024-01-02T00:00:00"},
        ):
            with self.subTest(query=query):
                self.assertEqual(self.client.get("/workspace/variance", query_string=query).status_code, 400)

    def test_variance_counts_each_sensor_once_if_it_moved(self):
        frame = pd.DataFrame({
            "sensor_name": ["one", "one", "one", "two"],
            "time": pd.to_datetime(["2024-01-01"] * 4),
            "latitude": [41.8, 41.8, 41.9, 41.9],
            "longitude": [-87.6] * 4,
            "aqi_value": [0.0, 0.0, 6.0, 4.0],
        })
        self.use_prepared_data(data_intake.PreparedData(
            time_series=frame,
            sensor_catalog=frame.drop_duplicates("sensor_name")[["sensor_name", "latitude", "longitude"]],
        ))
        response = self.client.get("/workspace/variance", query_string={
            "bin": "1h", "start": "2024-01-01T00:00:00", "end": "2024-01-01T00:00:00",
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["points"][0]["sensor_count"], 2)
        self.assertEqual(response.get_json()["points"][0]["variance"], 1.0)


if __name__ == "__main__":
    unittest.main()
