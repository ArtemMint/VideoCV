import threading

# Import GLib after Tracker so libgcc_s/OpenVINO initialize before GStreamer
from gi.repository import GLib

from Tracker import CameraTracker

if __name__ == "__main__":
    with CameraTracker(host="127.0.0.1", port=5000) as tracker:
        yolo_thread = threading.Thread(target=tracker.yolo_worker, daemon=True)
        yolo_thread.start()
        loop = GLib.MainLoop()
        try:
            loop.run()
        except KeyboardInterrupt:
            tracker.stop()
            loop.quit()
