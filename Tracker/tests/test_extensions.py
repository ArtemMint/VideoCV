"""Unit tests for DroneController and CameraTracker HUD/stats."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from MavLinkCTRL.controller import DroneController
from Tracker.controller import CameraTracker


class DroneControllerTests(unittest.TestCase):
    def _make_controller(self) -> tuple[DroneController, MagicMock]:
        fake_conn = MagicMock()
        fake_conn.target_system = 1
        fake_conn.target_component = 1
        fake_conn.mode_mapping.return_value = {"GUIDED": 4, "RTL": 6}
        with patch("MavLinkCTRL.controller.mavutil.mavlink_connection", return_value=fake_conn):
            ctrl = DroneController("udpin:localhost:14550")
        return ctrl, fake_conn

    def test_get_battery_status_returns_none_on_timeout(self) -> None:
        ctrl, fake_conn = self._make_controller()
        fake_conn.recv_match.return_value = None
        self.assertIsNone(ctrl.get_battery_status())

    def test_get_telemetry_returns_isolated_copy(self) -> None:
        ctrl, fake_conn = self._make_controller()
        pos_msg = SimpleNamespace(lat=504501000, lon=305234000, relative_alt=12500)
        bat_msg = SimpleNamespace(voltage_battery=12600, current_battery=150, battery_remaining=88)
        fake_conn.recv_match.side_effect = [pos_msg, bat_msg]

        snap = ctrl.get_telemetry()
        self.assertAlmostEqual(snap["latitude"], 50.4501)
        self.assertAlmostEqual(snap["longitude"], 30.5234)
        self.assertAlmostEqual(snap["altitude"], 12.5)
        self.assertEqual(snap["battery"], 88)

        snap["battery"] = 0
        self.assertEqual(ctrl.telemetry["battery"], 88)

    def test_smart_patrol_triggers_rtl_without_name_error(self) -> None:
        ctrl, _ = self._make_controller()
        with (
            patch.object(ctrl, "send_drone_by_coords") as mock_send,
            patch.object(ctrl, "get_battery_status", return_value=15),
            patch.object(ctrl, "rtl") as mock_rtl,
        ):
            ctrl.smart_patrol([(50.45, 30.52, 10.0)], min_battery=30)
            mock_send.assert_called_once_with(50.45, 30.52, 10.0, blocking=False)
            mock_rtl.assert_called_once()

    def test_smart_patrol_empty_waypoints_returns_immediately(self) -> None:
        ctrl, _ = self._make_controller()
        with patch.object(ctrl, "send_drone_by_coords") as mock_send:
            ctrl.smart_patrol([], min_battery=30)
            mock_send.assert_not_called()

    def test_arm_and_takeoff_calls_takeoff(self) -> None:
        ctrl, _ = self._make_controller()
        with (
            patch.object(ctrl, "set_mode") as mock_mode,
            patch.object(ctrl, "arm") as mock_arm,
            patch.object(ctrl, "takeoff") as mock_takeoff,
        ):
            ctrl.arm_and_takeoff(altitude=5)
            mock_mode.assert_called_once_with("GUIDED")
            mock_arm.assert_called_once()
            mock_takeoff.assert_called_once_with(5)


class CameraTrackerHudAndStatsTests(unittest.TestCase):
    def test_render_hud_modifies_top_bar_only(self) -> None:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        stats = {"ingest_fps": 30.0, "infer_fps": 15.2, "active_tracks": 2}
        telemetry = {"altitude": 12.3, "battery": 85}
        rendered = CameraTracker._render_hud(frame, stats, telemetry)
        self.assertEqual(rendered.shape, frame.shape)
        self.assertFalse(np.array_equal(rendered[:30], frame[:30]))
        np.testing.assert_array_equal(rendered[30:], frame[30:])

    def test_render_hud_handles_none_telemetry_values(self) -> None:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        stats = {"ingest_fps": 0.0, "infer_fps": 0.0, "active_tracks": 0}
        rendered = CameraTracker._render_hud(frame, stats, {"altitude": None, "battery": None})
        self.assertEqual(rendered.shape, frame.shape)

    def test_get_stats_initial_values(self) -> None:
        tracker = CameraTracker(host="127.0.0.1", port=5000, show_hud=True)
        stats = tracker.get_stats()
        self.assertEqual(stats["frames_ingested"], 0)
        self.assertEqual(stats["frames_inferred"], 0)
        self.assertEqual(stats["active_tracks"], 0)


if __name__ == "__main__":
    unittest.main()
