cmake_minimum_required(VERSION 3.18)
project(tracker_ops CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(OpenCV REQUIRED)

# Вказуємо шукати спочатку переданий Python3_EXECUTABLE
if(NOT Python3_EXECUTABLE)
    set(Python3_EXECUTABLE "${CMAKE_SOURCE_DIR}/.venv/bin/python")
endif()

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

# Отримуємо шлях до pybind11 через вказаний Python3_EXECUTABLE
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE PYBIND11_FOUND
)

if(NOT PYBIND11_FOUND EQUAL 0)
    message(FATAL_ERROR "pybind11 not found in ${Python3_EXECUTABLE}. Run: ${Python3_EXECUTABLE} -m pip install pybind11")
endif()

find_package(pybind11 CONFIG REQUIRED)

option(ENABLE_ASAN "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS
    "cpp/src/*.cpp"
    "cpp/bindings/*.cpp"
)

pybind11_add_module(tracker_ops ${SOURCES})
target_compile_options(tracker_ops PRIVATE
    -Wall -Wextra
    $<$<CONFIG:Release>:-O3>
    $<$<CONFIG:RelWithDebInfo>:-O2 -g>
    $<$<CONFIG:Debug>:-O0 -g>
)
target_include_directories(tracker_ops PRIVATE ${CMAKE_SOURCE_DIR}/cpp/include)
target_link_libraries(tracker_ops PRIVATE ${OpenCV_LIBS})

if(ENABLE_ASAN)
    target_compile_options(tracker_ops PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(tracker_ops PRIVATE -fsanitize=address,undefined)
endif()

install(TARGETS tracker_ops LIBRARY DESTINATION .)
