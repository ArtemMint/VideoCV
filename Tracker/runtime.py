"""Runtime bootstrap for OpenVINO, GStreamer, and optional C++ tracker_ops.

Important initialization order invariant:
GStreamer links ``libunwind.so.8``, which can override ``_Unwind_Resume`` and
abort on C++ exceptions thrown internally during OpenVINO device probing.
Preloading ``libgcc_s.so.1`` with ``RTLD_GLOBAL`` and probing OpenVINO *before*
importing ``gi`` / ``Gst`` prevents those crashes. Always import ``Tracker`` (or
this module) before ``from gi.repository import GLib, Gst``.
"""

from __future__ import annotations

import ctypes
import os
from typing import Any


def _bootstrap_openvino_before_gstreamer() -> None:
    """Stabilize C++ stack unwinding and initialize OpenVINO before loading GStreamer."""
    # 1. Keep GCC's unwinder globally visible before GStreamer pulls in libunwind.
    try:
        ctypes.CDLL("libgcc_s.so.1", mode=ctypes.RTLD_GLOBAL)
    except Exception:
        pass

    # 2. Disable OpenVINO telemetry background forks that can abort multithreaded apps.
    os.environ["OPENVINO_TELEMETRY_OPT_IN"] = "0"
    os.environ["OV_DISABLE_TELEMETRY"] = "1"
    os.environ["CI"] = "true"

    try:
        import openvino_telemetry

        openvino_telemetry.Telemetry.init = lambda self, *args, **kwargs: None
        openvino_telemetry.Telemetry.send = lambda self, *args, **kwargs: None
        openvino_telemetry.Telemetry.send_event = lambda self, *args, **kwargs: None
    except Exception:
        pass

    # 3. Probe OpenVINO devices early while GCC unwinding is active.
    try:
        import openvino as ov

        _ = ov.Core().available_devices
    except Exception:
        pass


_bootstrap_openvino_before_gstreamer()

import gi  # noqa: E402

gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # noqa: E402

if not Gst.is_initialized():
    Gst.init(None)

_tracker_ops: Any
try:
    import tracker_ops as _tracker_ops
except ImportError:
    _tracker_ops = None

tracker_ops: Any = _tracker_ops

__all__ = ["GLib", "Gst", "tracker_ops"]
