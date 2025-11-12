# 并行卷积神经网络项目完整报告

**项目名称**: Parallel CNN - 两层卷积神经网络的串行与并行实现  
**作者**: 并行计算课程项目  
**日期**: 2025年11月8日  
**版本**: v2.0 (优化版)

---

## 目录

1. [项目概述](#1-项目概述)
2. [项目结构](#2-项目结构)
3. [项目搭建过程](#3-项目搭建过程)
4. [核心代码实现](#4-核心代码实现)
5. [卷积神经网络原理](#5-卷积神经网络原理)
6. [OpenMP并行加速](#6-openmp并行加速)
7. [性能测试与分析](#7-性能测试与分析)
8. [优化历程](#8-优化历程)
9. [总结与展望](#9-总结与展望)

---

## 1. 项目概述

### 1.1 项目目标

本项目旨在实现一个简单的两层卷积神经网络，并通过OpenMP实现并行加速，学习和掌握：
- 卷积神经网络的基本原理
- C++面向对象编程
- OpenMP并行编程技术
- 性能分析和优化方法

### 1.2 技术栈

- **编程语言**: C++17
- **构建工具**: CMake 3.10+
- **并行框架**: OpenMP
- **开发环境**: Visual Studio Code + MSVC 2022
- **操作系统**: Windows 11

### 1.3 最终成果

✅ **成功实现6.83倍加速**
- 串行版本: 1092.2 ms
- 并行版本: 159.9 ms
- 并行效率: 85.4%

---

## 2. 项目结构

### 2.1 目录树

```
parallel-cnn/
├── CMakeLists.txt              # CMake构建配置文件
├── README.md                   # 项目说明文档
│
├── include/                    # 头文件目录
│   └── tensor.hpp              # Tensor类定义和函数声明
│
├── src/                        # 源代码目录
│   ├── main.cpp                # 主程序：测试和性能对比
│   ├── conv_serial.cpp         # 串行卷积实现
│   └── conv_openmp.cpp         # OpenMP并行卷积实现
│
├── docs/                       # 文档目录
│   ├── REPORT-v1.0.md          # 初始版本报告
│   └── COMPLETE_PROJECT_REPORT.md  # 完整项目报告（本文件）
│
├── results/                    # 测试结果目录
│   ├── performance_analysis.md     # 初始性能分析
│   └── optimized_performance_report.md  # 优化后性能报告
│
├── build/                      # CMake构建目录（自动生成）
│   ├── CMakeCache.txt
│   ├── ParallelCNN.sln         # Visual Studio解决方案
│   └── ...
│
└── bin/                        # 可执行文件目录（自动生成）
    └── Release/
        └── parallel_cnn.exe    # 编译生成的可执行文件
```

### 2.2 关键文件说明

#### 2.2.1 CMakeLists.txt
**作用**: CMake构建配置文件，定义项目的编译规则

**关键内容**:
- 设置C++17标准
- 查找并链接OpenMP库
- 配置编译选项和优化级别
- 定义源文件和可执行文件

#### 2.2.2 include/tensor.hpp
**作用**: 定义Tensor类和卷积函数接口

**关键内容**:
- Tensor类：4D张量的封装
- 卷积函数声明：串行和并行版本
- 辅助函数：输出维度计算等

#### 2.2.3 src/conv_serial.cpp
**作用**: 串行卷积的实现

**关键内容**:
- 标准的2D卷积算法
- 支持stride和padding
- 作为性能对比的基准

#### 2.2.4 src/conv_openmp.cpp
**作用**: OpenMP并行卷积的实现

**关键内容**:
- 使用OpenMP并行化
- 优化的内存访问模式
- 动态负载均衡

#### 2.2.5 src/main.cpp
**作用**: 主程序，包含测试和性能对比

**关键内容**:
- 两层卷积网络的构建
- 串行和并行版本的测试
- 性能计时和结果验证
- 加速比计算

---

## 3. 项目搭建过程

### 3.1 环境准备

#### 3.1.1 安装必要工具

1. **C++编译器**
   - Windows: Visual Studio 2022 (包含MSVC编译器)
   - 或 MinGW-w64

2. **CMake**
   - 下载并安装CMake 3.10+
   - 添加到系统PATH

3. **Visual Studio Code**
   - 安装VS Code
   - 安装扩展：C/C++, CMake Tools

4. **OpenMP**
   - MSVC自带OpenMP支持
   - 无需额外安装

### 3.2 项目初始化

#### 3.2.1 创建项目目录结构

```bash
mkdir parallel-cnn
cd parallel-cnn
mkdir include src docs results
```

#### 3.2.2 创建CMakeLists.txt

```cmake
cmake_minimum_required(VERSION 3.10)
project(ParallelCNN VERSION 1.0 LANGUAGES CXX)

# 设置C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找OpenMP
find_package(OpenMP)

# 包含目录
include_directories(${PROJECT_SOURCE_DIR}/include)

# 源文件
set(SOURCES
    src/main.cpp
    src/conv_serial.cpp
    src/conv_openmp.cpp
)

# 创建可执行文件
add_executable(parallel_cnn ${SOURCES})

# 链接OpenMP
if(OpenMP_CXX_FOUND)
    target_link_libraries(parallel_cnn PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(parallel_cnn PRIVATE USE_OPENMP)
endif()

# 设置输出目录
set_target_properties(parallel_cnn PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/bin
)

# 启用优化
if(MSVC)
    target_compile_options(parallel_cnn PRIVATE /W4 /O2)
else()
    target_compile_options(parallel_cnn PRIVATE -Wall -Wextra -O3)
endif()
```

### 3.3 编译和运行

#### 3.3.1 使用CMake编译

```bash
# 创建构建目录
mkdir build
cd build

# 配置项目
cmake ..

# 编译（Release模式）
cmake --build . --config Release

# 运行
cd ..
.\bin\Release\parallel_cnn.exe
```

#### 3.3.2 使用VS Code编译

1. 打开项目文件夹
2. Ctrl+Shift+P → "CMake: Configure"
3. F7 或 "CMake: Build"
4. 运行生成的可执行文件

---

## 4. 核心代码实现

### 4.1 Tensor类实现

#### 4.1.1 类设计

Tensor类是整个项目的核心数据结构，用于存储和操作4D张量。

**设计思路**:
- 使用一维数组存储多维数据（内存连续）
- 提供多维索引访问接口
- 支持常用操作：填充、随机初始化、打印等

#### 4.1.2 完整代码

```cpp
// include/tensor.hpp

#ifndef TENSOR_HPP
#define TENSOR_HPP

#include <vector>
#include <stdexcept>
#include <iostream>
#include <algorithm>

/**
 * @brief 4D Tensor类
 * 维度顺序: [batch, channels, height, width]
 * 
 * 内存布局: 连续存储，按行优先（C风格）
 * 索引计算: index = ((b*C + c)*H + h)*W + w
 */
class Tensor {
private:
    std::vector<float> data_;  // 数据存储（一维数组）
    int batch_;                // 批次大小
    int channels_;             // 通道数
    int height_;               // 高度
    int width_;                // 宽度

public:
    // 构造函数
    Tensor(int batch, int channels, int height, int width)
        : batch_(batch), channels_(channels), 
          height_(height), width_(width) {
        // 分配内存并初始化为0
        data_.resize(batch * channels * height * width, 0.0f);
    }

    // 默认构造函数
    Tensor() : batch_(0), channels_(0), height_(0), width_(0) {}

    // 获取维度信息
    int batch() const { return batch_; }
    int channels() const { return channels_; }
    int height() const { return height_; }
    int width() const { return width_; }
    size_t size() const { return data_.size(); }

    // 多维索引访问（带边界检查）
    float& at(int b, int c, int h, int w) {
        int index = ((b * channels_ + c) * height_ + h) * width_ + w;
        if (index < 0 || index >= static_cast<int>(data_.size())) {
            throw std::out_of_range("Tensor index out of range");
        }
        return data_[index];
    }

    const float& at(int b, int c, int h, int w) const {
        int index = ((b * channels_ + c) * height_ + h) * width_ + w;
        if (index < 0 || index >= static_cast<int>(data_.size())) {
            throw std::out_of_range("Tensor index out of range");
        }
        return data_[index];
    }

    // 直接数据访问（用于优化）
    float* data() { return data_.data(); }
    const float* data() const { return data_.data(); }

    // 填充指定值
    void fill(float value) {
        std::fill(data_.begin(), data_.end(), value);
    }

    // 随机填充
    void random_fill(float min_val = -1.0f, float max_val = 1.0f) {
        for (auto& val : data_) {
            val = min_val + static_cast<float>(rand()) / 
                  (static_cast<float>(RAND_MAX / (max_val - min_val)));
        }
    }

    // 打印张量信息
    void print_info() const {
        std::cout << "Tensor shape: [" << batch_ << ", " << channels_ 
                  << ", " << height_ << ", " << width_ << "]" << std::endl;
        std::cout << "Total elements: " << data_.size() << std::endl;
    }

    // 打印张量切片（用于调试）
    void print_slice(int b, int c) const {
        std::cout << "Tensor[" << b << "][" << c << "]:" << std::endl;
        for (int h = 0; h < height_; ++h) {
            for (int w = 0; w < width_; ++w) {
                std::cout << at(b, c, h, w) << " ";
            }
            std::cout << std::endl;
        }
    }
};

// 函数声明
void conv2d_serial(const Tensor& input, const Tensor& kernel, Tensor& output,
                   int stride = 1, int padding = 0);

void conv2d_openmp(const Tensor& input, const Tensor& kernel, Tensor& output,
                   int stride = 1, int padding = 0);

// 计算输出维度
inline int calc_output_dim(int input_dim, int kernel_dim, 
                          int stride, int padding) {
    return (input_dim + 2 * padding - kernel_dim) / stride + 1;
}

#endif // TENSOR_HPP
```

#### 4.1.3 关键设计点

**1. 内存布局**
```
4D张量 [B, C, H, W] 在内存中的存储：
[b0,c0,h0,w0] [b0,c0,h0,w1] ... [b0,c0,h0,wW-1]
[b0,c0,h1,w0] [b0,c0,h1,w1] ... [b0,c0,h1,wW-1]
...
[bB-1,cC-1,hH-1,wW-1]
```

**2. 索引计算公式**
```cpp
index = ((b * C + c) * H + h) * W + w
```
这个公式确保了多维索引到一维索引的正确映射。

**3. 为什么使用一维数组？**
- 内存连续，缓存友好
- 方便传递给底层库
- 支持直接指针访问（优化关键）

### 4.2 串行卷积实现

#### 4.2.1 算法原理

2D卷积的数学定义：
```
output[b,oc,oh,ow] = Σ Σ Σ input[b,ic,ih,iw] * kernel[oc,ic,kh,kw]
                     ic kh kw
```

其中：
- `ih = oh * stride - padding + kh`
- `iw = ow * stride - padding + kw`

#### 4.2.2 完整代码

```cpp
// src/conv_serial.cpp

#include "tensor.hpp"
#include <algorithm>
#include <cmath>

/**
 * @brief 串行2D卷积实现
 * 
 * @param input  输入张量 [batch, in_channels, in_height, in_width]
 * @param kernel 卷积核 [out_channels, in_channels, kernel_h, kernel_w]
 * @param output 输出张量 [batch, out_channels, out_height, out_width]
 * @param stride 步长
 * @param padding 填充
 */
void conv2d_serial(const Tensor& input, const Tensor& kernel, 
                   Tensor& output, int stride, int padding) {
    
    // 1. 获取所有维度信息
    int batch       = input.batch();
    int in_channels = input.channels();
    int in_height   = input.height();
    int in_width    = input.width();
    
    int out_channels = kernel.batch();  // kernel的batch维度是输出通道数
    int kernel_h     = kernel.height();
    int kernel_w     = kernel.width();
    
    int out_height   = output.height();
    int out_width    = output.width();
    
    // 2. 验证维度匹配
    if (kernel.channels() != in_channels) {
        throw std::runtime_error("Kernel channels must match input channels");
    }
    
    // 3. 初始化输出为0
    output.fill(0.0f);
    
    // 4. 七层嵌套循环执行卷积
    for (int b = 0; b < batch; ++b) {              // 遍历批次
        for (int oc = 0; oc < out_channels; ++oc) { // 遍历输出通道
            for (int oh = 0; oh < out_height; ++oh) { // 遍历输出高度
                for (int ow = 0; ow < out_width; ++ow) { // 遍历输出宽度
                    
                    float sum = 0.0f;  // 累加器
                    
                    // 对每个输出位置，遍历所有输入通道和卷积核
                    for (int ic = 0; ic < in_channels; ++ic) {
                        for (int kh = 0; kh < kernel_h; ++kh) {
                            for (int kw = 0; kw < kernel_w; ++kw) {
                                
                                // 计算输入位置
                                int ih = oh * stride - padding + kh;
                                int iw = ow * stride - padding + kw;
                                
                                // 边界检查（zero padding）
                                if (ih >= 0 && ih < in_height && 
                                    iw >= 0 && iw < in_width) {
                                    
                                    // 累加：输入 × 卷积核
                                    sum += input.at(b, ic, ih, iw) * 
                                           kernel.at(oc, ic, kh, kw);
                                }
                            }
                        }
                    }
                    
                    // 写入输出
                    output.at(b, oc, oh, ow) = sum;
                }
            }
        }
    }
}
```

#### 4.2.3 算法复杂度分析

**时间复杂度**: O(B × C_out × H_out × W_out × C_in × K_h × K_w)

其中：
- B: batch size
- C_out: 输出通道数
- H_out, W_out: 输出高度和宽度
- C_in: 输入通道数
- K_h, K_w: 卷积核大小

**空间复杂度**: O(B × C_in × H_in × W_in + C_out × C_in × K_h × K_w)

**示例计算**（Layer 2）:
- 输出: 64 × 128 × 128 = 1,048,576 个元素
- 每个元素: 32 × 3 × 3 = 288 次乘加
- 总计: ~302M 次浮点运算

### 4.3 OpenMP并行卷积实现

#### 4.3.1 并行策略

**核心思想**: 在输出通道维度并行化

**为什么选择这个维度？**
1. **数据独立性**: 不同输出通道的计算完全独立
2. **无写冲突**: 每个线程写入不同的内存位置
3. **粒度适中**: 每个通道的计算量足够大

#### 4.3.2 完整代码（优化版）

```cpp
// src/conv_openmp.cpp

#include "tensor.hpp"
#include <omp.h>
#include <stdexcept>
#include <algorithm>

/**
 * @brief OpenMP并行2D卷积实现（优化版）
 * 
 * 优化要点：
 * 1. 避免collapse(2)，只在单层循环并行
 * 2. 限制线程数为8，避免过多线程开销
 * 3. 使用直接指针访问，避免函数调用
 * 4. 动态调度，平衡负载
 */
void conv2d_openmp(const Tensor& input, const Tensor& kernel, 
                   Tensor& output, int stride, int padding) {
    
    // 1. 获取维度信息
    int batch       = input.batch();
    int in_channels = input.channels();
    int in_height   = input.height();
    int in_width    = input.width();

    int out_channels = kernel.batch();
    int kernel_h     = kernel.height();
    int kernel_w     = kernel.width();

    int out_height   = output.height();
    int out_width    = output.width();

    // 2. 验证维度
    if (kernel.channels() != in_channels) {
        throw std::runtime_error("Kernel channels must match input channels");
    }

    // 3. 初始化输出
    output.fill(0.0f);

    // 4. 获取直接指针（关键优化！）
    const float* input_data = input.data();
    const float* kernel_data = kernel.data();
    float* output_data = output.data();

    // 5. 设置合理的线程数（关键优化！）
#ifdef USE_OPENMP
    int num_threads = std::min(8, omp_get_max_threads());
    omp_set_num_threads(num_threads);
#endif

    // 6. 并行化：只在输出通道维度（关键优化！）
    //    使用动态调度平衡负载
#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int oc = 0; oc < out_channels; ++oc) {
        for (int b = 0; b < batch; ++b) {
            for (int oh = 0; oh < out_height; ++oh) {
                for (int ow = 0; ow < out_width; ++ow) {
                    
                    float sum = 0.0f;
                    
                    // 内层循环：卷积计算
                    for (int ic = 0; ic < in_channels; ++ic) {
                        for (int kh = 0; kh < kernel_h; ++kh) {
                            for (int kw = 0; kw < kernel_w; ++kw) {
                                
                                int ih = oh * stride - padding + kh;
                                int iw = ow * stride - padding + kw;
                                
                                if (ih >= 0 && ih < in_height &&
                                    iw >= 0 && iw < in_width) {
                                    
                                    // 直接指针访问（关键优化！）
                                    int input_idx = ((b * in_channels + ic) * 
                                                    in_height + ih) * in_width + iw;
                                    int kernel_idx = ((oc * in_channels + ic) * 
                                                     kernel_h + kh) * kernel_w + kw;
                                    
                                    sum += input_data[input_idx] * 
                                           kernel_data[kernel_idx];
                                }
                            }
                        }
                    }
                    
                    // 写回输出
                    int output_idx = ((b * out_channels + oc) * 
                                     out_height + oh) * out_width + ow;
                    output_data[output_idx] = sum;
                }
            }
        }
    }
}
```

#### 4.3.3 关键优化点详解

**优化1: 避免collapse(2)**

```cpp
// ❌ 问题代码（MSVC不支持）
#pragma omp parallel for collapse(2)
for (int b = 0; b < batch; ++b) {
    for (int oc = 0; oc < out_channels; ++oc) {

// ✅ 优化代码
#pragma omp parallel for schedule(dynamic, 1)
for (int oc = 0; oc < out_channels; ++oc) {
    for (int b = 0; b < batch; ++b) {
```

**原因**: MSVC对`collapse`支持不完善，会产生警告并降低性能。

**优化2: 限制线程数**

```cpp
int num_threads = std::min(8, omp_get_max_threads());
omp_set_num_threads(num_threads);
```

**原因**: 
- 20个线程开销太大
- 8个线程匹配物理核心数
- 减少线程竞争和上下文切换

**优化3: 直接指针访问**

```cpp
// ❌ 慢：频繁函数调用
sum += input.at(b, ic, ih, iw) * kernel.at(oc, ic, kh, kw);

// ✅ 快：直接指针访问
int input_idx = ((b * in_channels + ic) * in_height + ih) * in_width + iw;
sum += input_data[input_idx] * kernel_data[kernel_idx];
```

**收益**:
- 避免函数调用开销
- 减少边界检查
- 编译器更容易优化

**优化4: 动态调度**

```cpp
#pragma omp parallel for schedule(dynamic, 1)
```

**调度策略对比**:
- `static`: 静态分配，可能负载不均
- `dynamic`: 动态分配，自动平衡负载
- `chunk_size=1`: 细粒度分配

### 4.4 主程序实现

#### 4.4.1 测试框架设计

主程序需要完成：
1. 构建两层卷积网络
2. 分别测试串行和并行版本
3. 计时和性能对比
4. 验证结果正确性

#### 4.4.2 关键代码片段

```cpp
// src/main.cpp (关键部分)

void test_two_layer_conv() {
    // 1. 配置网络结构
    int batch = 1;
    int in_channels_1 = 3;      // RGB输入
    int in_height = 128;
    int in_width = 128;
    int out_channels_1 = 32;    // 第一层输出
    int out_channels_2 = 64;    // 第二层输出
    int kernel_size = 3;
    int stride = 1;
    int padding = 1;
    
    // 2. 创建输入和卷积核
    Tensor input(batch, in_channels_1, in_height, in_width);
    input.random_fill(-1.0f, 1.0f);
    
    Tensor kernel1(out_channels_1, in_channels_1, kernel_size, kernel_size);
    kernel1.random_fill(-0.5f, 0.5f);
    
    Tensor kernel2(out_channels_2, out_channels_1, kernel_size, kernel_size);
    kernel2.random_fill(-0.5f, 0.5f);
    
    // 3. 创建输出张量（串行和并行各一份）
    int out_height_1 = calc_output_dim(in_height, kernel_size, stride, padding);
    int out_width_1 = calc_output_dim(in_width, kernel_size, stride, padding);
    Tensor output1_serial(batch, out_channels_1, out_height_1, out_width_1);
    Tensor output1_openmp(batch, out_channels_1, out_height_1, out_width_1);
    
    int out_height_2 = calc_output_dim(out_height_1, kernel_size, stride, padding);
    int out_width_2 = calc_output_dim(out_width_1, kernel_size, stride, padding);
    Tensor output2_serial(batch, out_channels_2, out_height_2, out_width_2);
    Tensor output2_openmp(batch, out_channels_2, out_height_2, out_width_2);
    
    // 4. 测试串行版本
    Timer timer;
    timer.start();
    conv2d_serial(input, kernel1, output1_serial, stride, padding);
    double time_layer1_serial = timer.elapsed_ms();
    
    timer.start();
    conv2d_serial(output1_serial, kernel2, output2_serial, stride, padding);
    double time_layer2_serial = timer.elapsed_ms();
    
    // 5. 测试并行版本
    timer.start();
    conv2d_openmp(input, kernel1, output1_openmp, stride, padding);
    double time_layer1_openmp = timer.elapsed_ms();
    
    timer.start();
    conv2d_openmp(output1_openmp, kernel2, output2_openmp, stride, padding);
    double time_layer2_openmp = timer.elapsed_ms();
    
    // 6. 计算加速比
    double speedup_total = (time_layer1_serial + time_layer2_serial) / 
                          (time_layer1_openmp + time_layer2_openmp);
    
    // 7. 验证正确性
    float max_diff = 0.0f;
    for (int c = 0; c < output2_serial.channels(); ++c) {
        for (int h = 0; h < output2_serial.height(); ++h) {
            for (int w = 0; w < output2_serial.width(); ++w) {
                float diff = std::abs(output2_serial.at(0, c, h, w) - 
                                     output2_openmp.at(0, c, h, w));
                max_diff = std::max(max_diff, diff);
            }
        }
    }
    
    // 8. 输出结果
    std::cout << "Total Speedup: " << speedup_total << "x" << std::endl;
    std::cout << "Max difference: " << max_diff << std::endl;
}
```

---

## 5. 卷积神经网络原理

### 5.1 什么是卷积？

#### 5.1.1 数学定义

卷积是一种数学运算，在信号处理和图像处理中广泛应用。

**1D卷积**
