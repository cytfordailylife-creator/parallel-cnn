
if (-not (Test-Path build)) { mkdir build }
cd build

# 配置和编译
cmake ..
cmake --build . --config Release

# 返回根目录并运行
cd ..
.\bin\Release\parallel_cnn.exe
```

#### Windows CMD脚本
```cmd
@echo off
REM 创建构建目录
if not exist build mkdir build
cd build

REM 配置和编译
cmake ..
cmake --build . --config Release

REM 返回根目录并运行
cd ..
bin\Release\parallel_cnn.exe
