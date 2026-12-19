#include "FrameRingBuffer.hpp"
#include "NumpyMat.hpp"
#include <stdexcept>
#include <utility>

FrameRingBuffer::FrameRingBuffer(std::size_t capacity)
    : m_capacity(capacity), m_head(0), m_size(0)
{
    if (capacity == 0)
    {
        throw std::invalid_argument("FrameRingBuffer capacity must be greater than zero");
    }
    m_buffer.resize(capacity);
    m_pool.reserve(2);
}

std::size_t FrameRingBuffer::getCapacity() const noexcept
{
    return m_capacity;
}

std::size_t FrameRingBuffer::getSize() const noexcept
{
    return m_size.load(std::memory_order_acquire);
}

void FrameRingBuffer::clear()
{
    py::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(m_mutex);
    // НЕ викликаємо m_buffer.clear(), щоб зберегти capacity слотів і їхню пам'ять
    m_head = 0;
    m_size.store(0, std::memory_order_release);
}

void FrameRingBuffer::push(const py::array_t<std::uint8_t>& frame)
{
    cv::Mat input_frame = NumpyMat::numpyToMat(frame);
    if (input_frame.empty())
    {
        throw std::invalid_argument("FrameRingBuffer cannot push an empty frame");
    }

    py::gil_scoped_release release;

    // 1. Беремо вільний буфер з пулу під коротким локом
    cv::Mat slot;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_pool.empty())
        {
            slot = std::move(m_pool.back());
            m_pool.pop_back();
        }
    }

    // 2. Копіюємо ПОЗА м'ютексом; якщо на буфер ще посилається Python — не перезаписуємо його
    if (slot.u && CV_XADD(&slot.u->refcount, 0) > 1)
    {
        slot.release();
    }
    input_frame.copyTo(slot);

    // 3. Атомарно підміняємо слот у кільці під коротким локом
    cv::Mat evicted;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        evicted = std::move(m_buffer[m_head]);
        m_buffer[m_head] = std::move(slot);

        m_head = (m_head + 1) % m_capacity;
        const std::size_t cur_size = m_size.load(std::memory_order_relaxed);
        if (cur_size < m_capacity)
        {
            m_size.store(cur_size + 1, std::memory_order_release);
        }

        // Повертаємо витіснений буфер у пул, тільки якщо ми його єдиний власник
        if (!evicted.empty() && evicted.u && CV_XADD(&evicted.u->refcount, 0) == 1 && m_pool.size() < 2)
        {
            m_pool.push_back(std::move(evicted));
        }
    }
}

py::list FrameRingBuffer::getAsBatch() const
{
    std::vector<cv::Mat> frames_ref;
    {
        py::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(m_mutex);

        const std::size_t size = m_size.load(std::memory_order_relaxed);
        frames_ref.reserve(size);

        const std::size_t startIdx = (size < m_capacity) ? 0 : m_head;
        for (std::size_t i = 0; i < size; ++i)
        {
            const std::size_t idx = (startIdx + i) % m_capacity;
            // Shallow copy (тільки інкремент refcount) — zero-copy, без clone() під м'ютексом
            frames_ref.push_back(m_buffer[idx]);
        }
    }

    py::list frames;
    for (const auto& frame : frames_ref)
    {
        frames.append(NumpyMat::matToNumpy(frame));
    }
    return frames;
}
