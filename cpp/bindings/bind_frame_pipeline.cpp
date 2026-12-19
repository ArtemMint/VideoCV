#include <cstdint>
#include <stdexcept>
#include <vector>

#include <opencv2/opencv.hpp>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "NumpyMat.hpp"

namespace py = pybind11;

// NOTE: FramePipeline reuses internal scratch buffers and is NOT thread-safe
// for concurrent calls on the same instance without external synchronization.
class FramePipeline
{
  private:
    double m_low_threshold{50.0};
    double m_high_threshold{150.0};
    double m_min_contour_area{100.0};

    cv::Mat m_gray;
    cv::Mat m_blurred;
    cv::Mat m_edges;
    std::vector<std::vector<cv::Point>> m_contours;
    std::vector<cv::Vec4i> m_hierarchy;

  public:
    explicit FramePipeline(
        double low_threshold = 50.0,
        double high_threshold = 150.0,
        double min_contour_area = 100.0)
        : m_low_threshold(low_threshold),
          m_high_threshold(high_threshold),
          m_min_contour_area(min_contour_area)
    {
        if (m_low_threshold < 0.0 || m_high_threshold < m_low_threshold)
        {
            throw std::invalid_argument("Expected 0 <= low_threshold <= high_threshold");
        }
        if (m_min_contour_area < 0.0)
        {
            throw std::invalid_argument("min_contour_area must be non-negative");
        }
    }

    void process(py::array_t<std::uint8_t>& frame)
    {
        // Request writeable buffer because cv::rectangle draws directly into caller's NumPy memory.
        cv::Mat curr = NumpyMat::numpyToMat(frame, /*require_writeable=*/true);
        if (curr.empty())
        {
            throw std::invalid_argument("FramePipeline cannot process an empty frame");
        }
        if (curr.channels() != 3)
        {
            throw std::invalid_argument("FramePipeline expects a 3-channel BGR frame");
        }

        // Release GIL after validation so OpenCV work does not stall other Python threads.
        py::gil_scoped_release release;

        constexpr int kernel_size = 3;

        cv::cvtColor(curr, m_gray, cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(m_gray, m_blurred, cv::Size(3, 3), 1);
        cv::Canny(m_blurred, m_edges, m_low_threshold, m_high_threshold, kernel_size);

        m_contours.clear();
        m_hierarchy.clear();
        cv::findContours(m_edges, m_contours, m_hierarchy, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        for (const auto& contour : m_contours)
        {
            if (cv::contourArea(contour) > m_min_contour_area)
            {
                cv::rectangle(curr, cv::boundingRect(contour), cv::Scalar(0, 255, 0), 2);
            }
        }
    }
};

void init_frame_pipeline(py::module_& m)
{
    py::class_<FramePipeline>(m, "FramePipeline")
        .def(
            py::init<double, double, double>(),
            py::arg("low_threshold") = 50.0,
            py::arg("high_threshold") = 150.0,
            py::arg("min_contour_area") = 100.0)
        .def("process", &FramePipeline::process, py::arg("frame").noconvert());
}
