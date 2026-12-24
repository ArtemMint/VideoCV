#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include <opencv2/opencv.hpp>
#include <pybind11/pybind11.h>

#include "FrameRingBuffer.hpp"
#include "NumpyMat.hpp"

namespace py = pybind11;

py::array_t<uint8_t> combine_and_annotate(
    const py::array_t<uint8_t>& frame1_arr,
    const py::array_t<uint8_t>& frame2_arr,
    double fps)
{
    cv::Mat frame1 = NumpyMat::numpyToMat(frame1_arr);
    cv::Mat frame2 = NumpyMat::numpyToMat(frame2_arr);
    if (frame1.empty() || frame2.empty() || frame1.rows != frame2.rows || frame1.type() != frame2.type())
    {
        throw py::value_error("Frames must be non-empty and have matching height and type");
    }

    cv::Mat combined;
    {
        // Release GIL for OpenCV allocation/copy/drawing; re-acquire before matToNumpy().
        py::gil_scoped_release release;

        combined.create(frame1.rows, frame1.cols + frame2.cols, frame1.type());
        cv::Mat left = combined(cv::Rect(0, 0, frame1.cols, frame1.rows));
        cv::Mat right = combined(cv::Rect(frame1.cols, 0, frame2.cols, frame2.rows));

        frame1.copyTo(left);
        frame2.copyTo(right);

        cv::putText(left, "Original", cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 0), 2);
        const int fps_x = std::max(10, frame1.cols - 160);
        cv::putText(left, "FPS: " + std::to_string(static_cast<int>(fps)), cv::Point(fps_x, 30), cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 0), 2);
        cv::putText(right, "Annotated", cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 0), 2);
    }

    return NumpyMat::matToNumpy(combined);
}

py::array_t<uint8_t> render_roi_zoom(
    const py::array_t<uint8_t>& frame_arr,
    const py::sequence& tracks_seq,
    int selected_track_id,
    int zoom_size = 180)
{
    cv::Mat frame = NumpyMat::numpyToMat(frame_arr);
    if (frame.empty())
    {
        throw py::value_error("render_roi_zoom cannot process an empty frame");
    }

    bool found = false;
    int crop_x1 = 0, crop_y1 = 0, crop_x2 = 0, crop_y2 = 0;

    // Extract track coordinates while holding the GIL; py::object must not be touched after release.
    if (selected_track_id >= 0 && py::len(tracks_seq) > 0)
    {
        for (const auto& item : tracks_seq)
        {
            if (!py::isinstance<py::sequence>(item))
            {
                continue;
            }
            auto t = item.cast<py::sequence>();
            if (t.size() < 7 || t[6].is_none() || !py::isinstance<py::int_>(t[6]))
            {
                continue;
            }
            if (t[6].cast<int>() == selected_track_id)
            {
                crop_x1 = t[0].cast<int>();
                crop_y1 = t[1].cast<int>();
                crop_x2 = t[2].cast<int>();
                crop_y2 = t[3].cast<int>();
                found = true;
                break;
            }
        }
    }

    cv::Mat output;
    {
        // Release GIL for clone/resize/drawing; re-acquire before wrapping output in matToNumpy().
        py::gil_scoped_release release;
        output = frame.clone();

        if (found && zoom_size > 0)
        {
            crop_x1 = std::clamp(crop_x1, 0, frame.cols);
            crop_y1 = std::clamp(crop_y1, 0, frame.rows);
            crop_x2 = std::clamp(crop_x2, 0, frame.cols);
            crop_y2 = std::clamp(crop_y2, 0, frame.rows);

            if (crop_x2 > crop_x1 && crop_y2 > crop_y1)
            {
                const int crop_w = crop_x2 - crop_x1;
                const int crop_h = crop_y2 - crop_y1;
                cv::Mat cropped = frame(cv::Rect(crop_x1, crop_y1, crop_w, crop_h));

                // Aspect-preserving letterbox resize into a square zoom_size x zoom_size canvas.
                const double scale = std::min(
                    static_cast<double>(zoom_size) / static_cast<double>(crop_w),
                    static_cast<double>(zoom_size) / static_cast<double>(crop_h));
                const int new_w = std::clamp(static_cast<int>(std::floor(crop_w * scale + 0.5)), 1, zoom_size);
                const int new_h = std::clamp(static_cast<int>(std::floor(crop_h * scale + 0.5)), 1, zoom_size);
                const int pad_x = (zoom_size - new_w) / 2;
                const int pad_y = (zoom_size - new_h) / 2;
                const int interp = (scale < 1.0) ? cv::INTER_AREA : cv::INTER_LINEAR;

                cv::Mat resized;
                cv::resize(cropped, resized, cv::Size(new_w, new_h), 0, 0, interp);

                cv::Mat canvas = cv::Mat::zeros(zoom_size, zoom_size, frame.type());
                resized.copyTo(canvas(cv::Rect(pad_x, pad_y, new_w, new_h)));
                cv::rectangle(
                    canvas,
                    cv::Point(0, 0),
                    cv::Point(zoom_size - 1, zoom_size - 1),
                    cv::Scalar(0, 255, 255),
                    3);

                const int px = frame.cols - zoom_size - 10;
                const int py = frame.rows - zoom_size - 10;
                if (px >= 0 && py >= 0)
                {
                    canvas.copyTo(output(cv::Rect(px, py, zoom_size, zoom_size)));
                    const std::string label = "ZOOM #" + std::to_string(selected_track_id);
                    cv::putText(output, label, cv::Point(px + 5, std::max(15, py - 8)),
                                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
                }
            }
        }
    }

    return NumpyMat::matToNumpy(output);
}

void init_frame_ring_buffer(py::module_& m);
void init_frame_pipeline(py::module_& m);

PYBIND11_MODULE(tracker_ops, m)
{
    m.doc() = "High-performance C++ helper operations for CameraTracker";

    init_frame_ring_buffer(m);
    init_frame_pipeline(m);

    m.def(
        "combine_and_annotate",
        &combine_and_annotate,
        py::arg("frame1").noconvert(),
        py::arg("frame2").noconvert(),
        py::arg("fps"),
        "Hstacks two frames and draws telemetry labels");
    m.def(
        "render_roi_zoom",
        &render_roi_zoom,
        py::arg("frame").noconvert(),
        py::arg("tracks"),
        py::arg("selected_track_id"),
        py::arg("zoom_size") = 180,
        "Renders a zoomed-in PiP of the selected ROI");
}
