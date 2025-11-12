# 并行卷积神经网络项目 (Parallel CNN Project)

**版本**: v1.0  
**课程**: 并行计算课程项目  
**目标**: 实现两层卷积神经网络的串行和并行版本

---

## 📋 项目简介

本项目实现了一个简单的两层卷积神经网络，用于学习和比较串行与并行计算的性能差异。项目包含：

- ✅ 完整的串行卷积实现
- 🔄 OpenMP并行实现框架（待完成）
- 📊 性能测试和计时工具
- 📝 详细的项目文档

---

## 📁 项目结构

```
parallel-cnn/
├── CMakeLists.txt              # CMake构建配置
├── README.md                   # 本文件
├── include/
│   └── tensor.hpp              # Tensor类定义和函数声明
├── src/
│   ├── conv_serial.cpp         # 串行卷积实现
│   ├── conv_openmp.cpp         # OpenMP并行实现（待完成）
│   └── main.cpp                # 主程序和测试代码
├── docs/
│   └── REPORT-v1.0.md          # 详细项目报告
└── results/                    # 性能测试结果目录
```

---

## 🚀 快速开始

### 前置要求

- **C++编译器**: 支持C++17标准
  - Windows: MSVC 2017+, MinGW-w64, 或 Clang
  - Linux: GCC 7+, Clang 5+
  - macOS: Clang (Xcode Command Line Tools)
- **CMake**: 3.10或更高版本
- **OpenMP**: 可选，用于并行实现

### 方法1: 使用CMake命令行编译

```bash
# 1. 进入项目目录
cd parallel-cnn

# 2. 创建构建目录
mkdir build
cd build

# 3. 配置项目
cmake ..

# 4. 编译
cmake --build .

# 5. 运行程序
# Windows:
.\bin\Debug\parallel_cnn.exe
# 或 Release版本:
.\bin\Release\parallel_cnn.exe

# Linux/macOS:
./bin/parallel_cnn
```

### 方法2: 使用VS Code编译

1. **安装必要的VS Code扩展**:
   - C/C++ (Microsoft)
   - CMake Tools (Microsoft)

2. **打开项目**:
   - 在VS Code中打开 `parallel-cnn` 文件夹

3. **配置CMake**:
   - 按 `Ctrl+Shift+P` (Windows/Linux) 或 `Cmd+Shift+P` (macOS)
   - 输入并选择 "CMake: Configure"
   - 选择合适的编译器工具链

4. **编译项目**:
   - 按 `F7` 或点击底部状态栏的 "Build" 按钮
   - 或使用命令面板: "CMake: Build"

5. **运行程序**:
   - 在终端中运行生成的可执行文件
   - 或使用VS Code的调试功能 (F5)

### 方法3: Windows下使用Visual Studio

```bash
# 1. 生成Visual Studio解决方案
cd parallel-cnn
mkdir build
cd build
cmake .. -G "Visual Studio 16 2019"  # 或其他版本

# 2. 打开生成的 .sln 文件
# 3. 在Visual Studio中编译和运行
```

---

## 🔧 编译选项

### Debug模式（默认）

```bash
cmake .. -DCMAKE_BUILD_TYPE=Debug
cmake --build .
```

### Release模式（优化性能）

```bash
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build .
```

### 启用OpenMP（如果可用）

CMake会自动检测并启用OpenMP。如果需要手动指定：

```bash
# Windows (MSVC)
cmake .. -DCMAKE_CXX_FLAGS="/openmp"

# Linux/macOS (GCC)
cmake .. -DCMAKE_CXX_FLAGS="-fopenmp"
```

---

## 📊 运行示例

成功编译后，运行程序将看到类似输出：

```
========================================
  Parallel CNN Project - Two Layer Test
========================================

=== Testing Two-Layer Convolution ===

Configuration:
  Input: [1, 3, 32, 32]
  Layer 1: 3 -> 16 channels, kernel=3x3
  Layer 2: 16 -> 32 channels, kernel=3x3

Running Serial Implementation...
  Layer 1 time: 45.234 ms
  Layer 2 time: 123.456 ms
  Total time:   168.690 ms

Output Statistics:
  Layer 1 output shape: [1, 16, 32, 32]
  Layer 2 output shape: [1, 32, 32, 32]
  Final output min:  -12.345
  Final output max:  15.678
  Final output mean: 0.123

Note: OpenMP implementation currently uses serial version.
      Implement parallel version in conv_openmp.cpp for speedup.

========================================
Test completed successfully!
========================================
```

---

## 🎯 下一步工作

### 1. 实现OpenMP并行版本

编辑 `src/conv_openmp.cpp`，实现并行卷积：

```cpp
void conv2d_openmp(const Tensor& input, const Tensor& kernel, Tensor& output,
                   int stride, int padding) {
    // 获取维度信息
    int batch = input.batch();
    int out_channels = kernel.batch();
    // ... 其他维度
    
    // 初始化输出
    output.fill(0.0f);
    
    // 并行化外层循环
    #ifdef USE_OPENMP
    #pragma omp parallel for collapse(2)
    #endif
    for (int b = 0; b < batch; ++b) {
        for (int oc = 0; oc < out_channels; ++oc) {
            // ... 卷积计算
        }
    }
}
```

### 2. 性能测试

修改 `main.cpp` 添加OpenMP版本的测试：

```cpp
// 测试OpenMP版本
timer.start();
conv2d_openmp(input, kernel1, output1_omp, stride_1, padding_1);
double time_layer1_openmp = timer.elapsed_ms();
// ... 计算加速比
```

### 3. 参数调优

在 `main.cpp` 中尝试不同的配置：

- 更大的输入尺寸 (64×64, 128×128)
- 更多的通道数
- 不同的批次大小
- 不同的卷积核大小

---

## 📚 项目文档

详细的项目报告请查看: [`docs/REPORT-v1.0.md`](docs/REPORT-v1.0.md)

报告内容包括：
- 项目概述和目标
- 核心实现细节
- 算法复杂度分析
- 性能测试方法
- 优化建议
- 参考资料

---

## 🐛 常见问题

### Q1: CMake找不到编译器

**解决方案**:
- Windows: 安装Visual Studio或MinGW-w64
- Linux: `sudo apt-get install build-essential cmake`
- macOS: `xcode-select --install`

### Q2: 找不到OpenMP

**解决方案**:
- Windows (MSVC): 默认支持，无需额外安装
- Linux: `sudo apt-get install libomp-dev`
- macOS: `brew install libomp`

### Q3: 编译错误 "C++17 features not supported"

**解决方案**:
- 确保使用较新版本的编译器
- GCC 7+, Clang 5+, MSVC 2017+

### Q4: 程序运行很慢

**解决方案**:
- 使用Release模式编译: `cmake .. -DCMAKE_BUILD_TYPE=Release`
- 启用编译器优化选项

---

## 📈 性能优化建议

1. **编译优化**:
   - 使用 `-O3` 或 `/O2` 优化级别
   - 启用 `-march=native` 利用CPU特性

2. **算法优化**:
   - 循环重排序提高缓存命中率
   - 使用im2col + GEMM方法
   - SIMD向量化

3. **并行优化**:
   - 合理设置OpenMP线程数
   - 减少false sharing
   - 优化数据局部性

---

## 🤝 贡献指南

欢迎提交改进建议！可以：

1. Fork本项目
2. 创建特性分支
3. 提交改进
4. 发起Pull Request

---

## 📄 许可证

本项目仅用于教学目的。

---

## 👥 作者

- 课程项目 - 并行计算
- 日期: 2025年11月

---

## 📞 联系方式

如有问题，请通过以下方式联系：
- 课程论坛
- 邮件: [待填写]

---

**祝学习愉快！🎓**
