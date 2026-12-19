#include <cstdint>
#include <stdexcept>
#include <vector>

#include <opencv2/opencv.hpp>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "NumpyMat.hpp"

namespace py = pybind11;

class FramePipeline
{
  private:
    cv::Mat m_gray;
    cv::Mat m_blurred;
    cv::Mat m_edges;
    std::vector<std::vector<cv::Point>> m_contours;
    std::vector<cv::Vec4i> m_hierarchy;

  public:
    void process(py::array_t<std::uint8_t>& frame)
    {
        cv::Mat curr = NumpyMat::numpyToMat(frame, /*require_writeable=*/true);
        if (curr.empty())
        {
            throw std::invalid_argument("FramePipeline cannot process an empty frame");
        }
        if (curr.channels() != 3)
        {
            throw std::invalid_argument("FramePipeline expects a 3-channel BGR frame");
        }

        py::gil_scoped_release release;

        constexpr double lowThreshold = 50.0;
        constexpr double highThreshold = 150.0;
        constexpr int kernel_size = 3;

        cv::cvtColor(curr, m_gray, cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(m_gray, m_blurred, cv::Size(3, 3), 1);
        cv::Canny(m_blurred, m_edges, lowThreshold, highThreshold, kernel_size);

        m_contours.clear();
        m_hierarchy.clear();
        cv::findContours(m_edges, m_contours, m_hierarchy, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        for (const auto& contour : m_contours)
        {
            if (cv::contourArea(contour) > 100.0)
            {
                cv::rectangle(curr, cv::boundingRect(contour), cv::Scalar(0, 255, 0), 2);
            }
        }
    }
};

void init_frame_pipeline(py::module_& m)
{
    py::class_<FramePipeline>(m, "FramePipeline")
        .def(py::init<>())
        .def("process", &FramePipeline::process, py::arg("frame").noconvert());
    }
