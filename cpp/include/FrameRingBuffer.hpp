#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#include <opencv2/core.hpp>
#include <pybind11/numpy.h>

namespace py = pybind11;

class FrameRingBuffer
{
  private:
    const std::size_t m_capacity{30};

    // Align mutex to a cache line to avoid false sharing with adjacent metadata/atomics.
    alignas(64) mutable std::mutex m_mutex;
    std::vector<cv::Mat> m_buffer{};
    std::vector<cv::Mat> m_pool{};
    std::size_t m_head{0};
    // Atomic for lock-free getSize(); mutations always happen under m_mutex with release ordering.
    std::atomic<std::size_t> m_size{0};

  public:
    explicit FrameRingBuffer(std::size_t capacity = 30);

    void push(const py::array_t<std::uint8_t>& frame);

    py::list getAsBatch() const;

    std::size_t getCapacity() const noexcept;
    std::size_t getSize() const noexcept;
    void clear();
};
