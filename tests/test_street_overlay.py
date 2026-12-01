import os
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

import app


class StreetOverlayTests(unittest.TestCase):
    def setUp(self):
        app._load_street_overlay.cache_clear()

    def tearDown(self):
        app._load_street_overlay.cache_clear()

    def test_vercel_disables_osmnx_disk_cache(self):
        env = os.environ.copy()
        env["VERCEL"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        code = (
            "import app; import osmnx._http as http; "
            "from unittest.mock import patch; "
            "assert not app.ox.settings.use_cache; "
            "p = patch('pathlib.Path.mkdir', side_effect=OSError('read-only filesystem')); "
            "p.start(); "
            "http._save_to_cache('https://example.invalid/', {}, True); "
            "assert http._retrieve_from_cache('https://example.invalid/') is None; "
            "p.stop()"
        )
        result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_failure_is_not_cached_and_success_is_cached(self):
        graph = Mock()
        graph.number_of_nodes.return_value = 2
        graph.number_of_edges.return_value = 1
        line = Mock()
        line.geom_type = "LineString"
        line.xy = ([-87.6, -87.7], [41.8, 41.9])
        osmnx = Mock()
        osmnx.graph_from_place.side_effect = [OSError("read-only filesystem"), graph]
        osmnx.graph_to_gdfs.return_value.geometry = [line]

        with patch.object(app, "ox", osmnx), self.assertLogs(app.app.logger, level="ERROR"):
            failed = app._build_street_overlay()
            loaded = app._build_street_overlay()
            cached = app._build_street_overlay()

        self.assertFalse(failed["available"])
        self.assertIn("read-only filesystem", failed["summary"][0])
        self.assertTrue(loaded["available"])
        self.assertEqual(loaded["lat"], [41.8, 41.9, None])
        self.assertEqual(loaded, cached)
        self.assertEqual(osmnx.graph_from_place.call_count, 2)


if __name__ == "__main__":
    unittest.main()
