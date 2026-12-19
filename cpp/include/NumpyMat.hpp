#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

#include <opencv2/core.hpp>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace NumpyMat
{
inline cv::Mat numpyToMat(const py::array_t<std::uint8_t>& input, bool require_writeable = false)
{
    // require_writeable=true enforces PyBUF_WRITABLE so in-place ops fail fast on read-only arrays.
    const py::buffer_info buffer = input.request(require_writeable);

    if (buffer.ndim != 2 && buffer.ndim != 3)
    {
        throw py::value_error("Expected a 2D grayscale or 3D color uint8 NumPy array");
    }

    const py::ssize_t rows = buffer.shape[0];
    const py::ssize_t cols = buffer.shape[1];
    if (rows == 0 || cols == 0)
    {
        return cv::Mat{};
    }

    const int channels = buffer.ndim == 3 ? static_cast<int>(buffer.shape[2]) : 1;
    if (channels != 1 && channels != 3 && channels != 4)
    {
        throw py::value_error("Expected 1, 3, or 4 channels");
    }

    // Allow padded row strides (strides[0] >= row bytes) while requiring contiguous pixels/channels.
    const py::ssize_t elem_size = static_cast<py::ssize_t>(channels);
    if (buffer.strides[0] < cols * elem_size ||
        buffer.strides[1] != elem_size ||
        (buffer.ndim == 3 && buffer.strides[2] != 1))
    {
        throw py::value_error("Expected a row-major uint8 NumPy array with contiguous pixels/channels");
    }

    // Non-owning view (mat.u == nullptr) backed by NumPy memory; must not outlive `input`.
    const int type = CV_MAKETYPE(CV_8U, channels);
    return cv::Mat(
        static_cast<int>(rows),
        static_cast<int>(cols),
        type,
        buffer.ptr,
        static_cast<std::size_t>(buffer.strides[0]));
}

inline py::array_t<std::uint8_t> matToNumpy(const cv::Mat& mat)
{
    if (mat.empty())
    {
        throw py::value_error("Cannot convert an empty cv::Mat");
    }
    if (mat.depth() != CV_8U)
    {
        throw py::value_error("Expected a CV_8U cv::Mat");
    }

    // Share OpenCV's UMatData refcount zero-copy when owned; clone only non-owning views (mat.u == nullptr).
    auto mat_owner = std::make_unique<cv::Mat>(mat.u ? mat : mat.clone());
    cv::Mat* raw_ptr = mat_owner.get();

    // Capsule keeps the cv::Mat header (and its UMatData refcount) alive until Python frees the ndarray.
    py::capsule owner(mat_owner.release(), [](void* pointer)
                      { delete static_cast<cv::Mat*>(pointer); });

    if (raw_ptr->channels() == 1)
    {
        const std::array<py::ssize_t, 2> shape{raw_ptr->rows, raw_ptr->cols};
        const std::array<py::ssize_t, 2> strides{
            static_cast<py::ssize_t>(raw_ptr->step[0]),
            static_cast<py::ssize_t>(raw_ptr->elemSize1())};
        return py::array_t<std::uint8_t>(shape, strides, raw_ptr->data, owner);
    }

    const std::array<py::ssize_t, 3> shape{raw_ptr->rows, raw_ptr->cols, raw_ptr->channels()};
    const std::array<py::ssize_t, 3> strides{
        static_cast<py::ssize_t>(raw_ptr->step[0]),
        static_cast<py::ssize_t>(raw_ptr->elemSize()),
        static_cast<py::ssize_t>(raw_ptr->elemSize1())};

    return py::array_t<std::uint8_t>(shape, strides, raw_ptr->data, owner);
}
} // namespace NumpyMat
