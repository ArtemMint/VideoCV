"""Unit tests for the C++ tracker_ops pybind11 extension."""

from __future__ import annotations

import threading
import unittest

import numpy as np

import tracker_ops


class FrameRingBufferTests(unittest.TestCase):
    def test_zero_capacity_raises(self) -> None:
        with self.assertRaises(ValueError):
            tracker_ops.FrameRingBuffer(0)

    def test_push_wrap_around_and_order(self) -> None:
        buf = tracker_ops.FrameRingBuffer(capacity=3)
        self.assertEqual(buf.get_capacity(), 3)
        self.assertEqual(buf.get_size(), 0)

        for value in range(5):
            frame = np.full((16, 16, 3), value, dtype=np.uint8)
            buf.push(frame)

        self.assertEqual(buf.get_size(), 3)
        batch = buf.get_as_batch()
        self.assertEqual(len(batch), 3)
        self.assertEqual([int(f[0, 0, 0]) for f in batch], [2, 3, 4])

    def test_refcount_safety_after_get_as_batch(self) -> None:
        buf = tracker_ops.FrameRingBuffer(capacity=2)
        buf.push(np.full((32, 32, 3), 10, dtype=np.uint8))
        buf.push(np.full((32, 32, 3), 20, dtype=np.uint8))

        held_batch = buf.get_as_batch()
        # Overwrite ring buffer multiple times while Python still holds references
        for val in range(30, 40):
            buf.push(np.full((32, 32, 3), val, dtype=np.uint8))

        # Previously fetched zero-copy views must not be corrupted
        self.assertEqual(int(held_batch[0][0, 0, 0]), 10)
        self.assertEqual(int(held_batch[1][0, 0, 0]), 20)

    def test_rejects_empty_and_non_uint8_and_non_contiguous(self) -> None:
        buf = tracker_ops.FrameRingBuffer(capacity=2)
        with self.assertRaises(ValueError):
            buf.push(np.empty((0, 0, 3), dtype=np.uint8))
        with self.assertRaises(TypeError):
            buf.push(np.zeros((16, 16, 3), dtype=np.float32))
        non_contig = np.zeros((16, 16, 3), dtype=np.uint8)[:, ::2, :]
        with self.assertRaises(ValueError):
            buf.push(non_contig)

    def test_clear_resets_size(self) -> None:
        buf = tracker_ops.FrameRingBuffer(capacity=4)
        buf.push(np.zeros((8, 8, 3), dtype=np.uint8))
        self.assertEqual(buf.get_size(), 1)
        buf.clear()
        self.assertEqual(buf.get_size(), 0)
        self.assertEqual(buf.get_as_batch(), [])

    def test_concurrent_push_and_get_as_batch(self) -> None:
        buf = tracker_ops.FrameRingBuffer(capacity=8)
        errors: list[Exception] = []

        def producer() -> None:
            try:
                for i in range(100):
                    buf.push(np.full((24, 24, 3), i % 255, dtype=np.uint8))
            except Exception as exc:
                errors.append(exc)

        def consumer() -> None:
            try:
                for _ in range(100):
                    batch = buf.get_as_batch()
                    for item in batch:
                        self.assertEqual(item.shape, (24, 24, 3))
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=producer)
        t2 = threading.Thread(target=consumer)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        self.assertEqual(errors, [])


class FramePipelineTests(unittest.TestCase):
    def test_process_in_place_and_configurable_thresholds(self) -> None:
        pipeline = tracker_ops.FramePipeline(
            low_threshold=40.0, high_threshold=120.0, min_contour_area=50.0
        )
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        frame[30:80, 30:80] = 255  # bright square with strong edges
        pipeline.process(frame)
        # Green bounding box should have been drawn onto the frame
        self.assertTrue(
            np.any((frame[:, :, 1] == 255) & (frame[:, :, 0] == 0) & (frame[:, :, 2] == 0))
        )

    def test_rejects_readonly_empty_and_invalid_params(self) -> None:
        pipeline = tracker_ops.FramePipeline()
        readonly = np.zeros((32, 32, 3), dtype=np.uint8)
        readonly.setflags(write=False)
        with self.assertRaises(ValueError):
            pipeline.process(readonly)
        with self.assertRaises(ValueError):
            pipeline.process(np.empty((0, 0, 3), dtype=np.uint8))
        with self.assertRaises(ValueError):
            pipeline.process(np.zeros((32, 32), dtype=np.uint8))
        with self.assertRaises(ValueError):
            tracker_ops.FramePipeline(low_threshold=200.0, high_threshold=100.0)


class HelperOpsTests(unittest.TestCase):
    def test_render_roi_zoom_cpp(self) -> None:
        frame = np.zeros((300, 300, 3), dtype=np.uint8)
        frame[50:100, 50:100] = (0, 0, 255)
        tracks = [(50, 50, 100, 100, "car", 0.9, 7)]
        out = tracker_ops.render_roi_zoom(frame, tracks, 7, 100)
        self.assertEqual(out.shape, frame.shape)
        self.assertFalse(np.array_equal(out, frame))

    def test_render_roi_zoom_accepts_tuple_skips_none_and_preserves_aspect(self) -> None:
        frame = np.zeros((300, 300, 3), dtype=np.uint8)
        frame[40:80, 40:160] = (0, 220, 0)  # 120x40 (3:1) wide ROI
        tracks = (
            (10, 10, 30, 30, "car", 0.8, None),
            (40, 40, 160, 80, "truck", 0.95, 7),
        )
        zoom_size = 90
        out = tracker_ops.render_roi_zoom(frame, tracks, 7, zoom_size)
        px = 300 - zoom_size - 10
        py = 300 - zoom_size - 10
        pip = out[py : py + zoom_size, px : px + zoom_size]
        # 120x40 scaled into 90x90 -> 90x30 with pad_y=30; top/bottom letterbox bars stay black
        np.testing.assert_array_equal(pip[10, 45], (0, 0, 0))
        np.testing.assert_array_equal(pip[80, 45], (0, 0, 0))
        self.assertGreater(int(pip[45, 45, 1]), 150)

    def test_combine_and_annotate_cpp(self) -> None:
        f1 = np.zeros((240, 320, 3), dtype=np.uint8)
        f2 = np.full((240, 320, 3), 128, dtype=np.uint8)
        combined = tracker_ops.combine_and_annotate(f1, f2, 29.7)
        self.assertEqual(combined.shape, (240, 640, 3))
        with self.assertRaises(ValueError):
            tracker_ops.combine_and_annotate(f1, np.zeros((100, 320, 3), dtype=np.uint8), 30.0)


if __name__ == "__main__":
    unittest.main()
