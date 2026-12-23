"""Webcam demo exercising C++ tracker_ops FrameRingBuffer and FramePipeline."""

from __future__ import annotations

import cv2

import tracker_ops

DEFAULT_FPS = 30.0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480


def main() -> None:
    """Capture webcam frames, buffer them in a C++ ring buffer, and run Canny/contour drawing."""
    ring_buffer = tracker_ops.FrameRingBuffer(capacity=30)
    pipeline = tracker_ops.FramePipeline()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, DEFAULT_FPS)

    if not cap.isOpened():
        print("Error: Could not open video stream.")
        return

    timer = cv2.TickMeter()
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                print("Stream ended or failed to read a non-empty frame.")
                break

            ring_buffer.push(frame)

            timer.start()
            pipeline.process(frame)
            timer.stop()

            cv2.imshow("Video Playback", frame)
            print(f"Frame processed in {timer.getTimeSec() * 1000.0:.2f} ms")
            timer.reset()

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        batch_frames = ring_buffer.get_as_batch()
        if batch_frames:
            cv2.imshow("Oldest Frame in Buffer", batch_frames[0])
            cv2.imshow("Newest Frame in Buffer", batch_frames[-1])
            cv2.waitKey(0)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
