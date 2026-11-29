import os
import unittest
from unittest.mock import Mock, patch

import requests

import app
from core import config


def census_response():
    response = Mock()
    response.headers = {"Content-Type": "application/json"}
    response.json.return_value = [
        ["NAME", "B01003_001E", "B19013_001E", "B02001_002E", "B02001_003E", "B02001_005E", "state", "county", "tract"],
        ["Tract 1", "100", "50000", "50", "30", "10", "17", "031", "000100"],
    ]
    return response


class CensusKeyTests(unittest.TestCase):
    def setUp(self):
        app._census_tract_frame_cached.cache_clear()

    def tearDown(self):
        app._census_tract_frame_cached.cache_clear()

    def test_environment_key_takes_precedence_and_is_used_for_each_year(self):
        with patch.dict(os.environ, {config.CENSUS_API_KEY_ENV_VAR: " env-key "}), \
                patch.object(app, "dotenv_values") as dotenv, \
                patch.object(app.requests, "get", return_value=census_response()) as get:
            app._census_tract_frame(2023)
            app._census_tract_frame(2022)
            app._census_tract_frame(2023)
        dotenv.assert_not_called()
        self.assertEqual(get.call_count, 2)
        self.assertEqual([call.kwargs["params"]["key"] for call in get.call_args_list], ["env-key", "env-key"])

    def test_dotenv_key_and_key_rotation(self):
        with patch.dict(os.environ, {}, clear=True), \
                patch.object(app, "dotenv_values", side_effect=[{"CENSUS_API_KEY": "first"}, {"CENSUS_API_KEY": "second"}]), \
                patch.object(app.requests, "get", return_value=census_response()) as get:
            app._census_tract_frame(2023)
            app._census_tract_frame(2023)
        self.assertEqual([call.kwargs["params"]["key"] for call in get.call_args_list], ["first", "second"])

    def test_missing_key_fails_before_network_request(self):
        with patch.dict(os.environ, {}, clear=True), \
                patch.object(app, "dotenv_values", return_value={}), \
                patch.object(app.requests, "get") as get:
            with self.assertRaisesRegex(RuntimeError, "Census API key required"):
                app._census_tract_frame(2023)
        get.assert_not_called()

    def test_request_error_does_not_expose_key_in_overlay(self):
        with patch.dict(os.environ, {config.CENSUS_API_KEY_ENV_VAR: "dummy-secret"}), \
                patch.object(app.requests, "get", side_effect=requests.ConnectionError("url?key=dummy-secret")):
            overlay = app._build_census_overlay("median_income", "single", 2023, 2022)
        self.assertFalse(overlay["available"])
        self.assertIn("Census API request failed", overlay["summary"][0])
        self.assertNotIn("dummy-secret", str(overlay))

    def test_non_json_response_does_not_expose_body(self):
        response = Mock()
        response.headers = {"Content-Type": "text/plain"}
        response.text = "invalid dummy-secret"
        with patch.dict(os.environ, {config.CENSUS_API_KEY_ENV_VAR: "dummy-secret"}), \
                patch.object(app.requests, "get", return_value=response):
            with self.assertRaises(RuntimeError) as error:
                app._census_tract_frame(2023)
        self.assertNotIn("dummy-secret", str(error.exception))


if __name__ == "__main__":
    unittest.main()
