cmake_minimum_required(VERSION 3.10)
project(ParallelCNN VERSION 1.0 LANGUAGES CXX)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find OpenMP (optional for now, will be used later)
find_package(OpenMP)

# Include directories
include_directories(${PROJECT_SOURCE_DIR}/include)

# Source files
set(SOURCES
    src/main.cpp
    src/conv_serial.cpp
    src/conv_openmp.cpp
)

# Create executable
add_executable(parallel_cnn ${SOURCES})

# Link OpenMP if available
if(OpenMP_CXX_FOUND)
    target_link_libraries(parallel_cnn PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(parallel_cnn PRIVATE USE_OPENMP)
endif()

# Set output directory
set_target_properties(parallel_cnn PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/bin
)

# Enable warnings
if(MSVC)
    target_compile_options(parallel_cnn PRIVATE /W4)
else()
    target_compile_options(parallel_cnn PRIVATE -Wall -Wextra -pedantic)
endif()
