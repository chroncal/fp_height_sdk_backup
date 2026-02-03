# 前排人员身高识别SDK

## 项目简介

本项目是一个基于 C++ 的前排乘客身高检测 SDK，用于检测车内前排主/副驾乘客身高状态，判断是否需要调整座椅。

### 核心功能

- ✅ 主驾驶和副驾驶独立检测
- ✅ 三种身高状态判断：过高、正常、过矮
- ✅ 基于ROI的精准判断，有效排除后排干扰
- ✅ 支持图片、视频、摄像头三种输入模式
- ✅ 实时FPS显示

### 技术栈

- **编程语言**: C++17
- **图像处理**: OpenCV 3.4.16
- **推理框架**: ONNX Runtime 1.13.1
- **部署环境**: Ubuntu 22.04

## 目录结构

```
fp_height_sdk/
├── example/
│   ├── main.cc        # 示例程序源码
│   └── run.sh         # 一键运行脚本
├── include/
│   ├── opencv2/       # OpenCV 头文件
│   └── simple_api.h   # SDK 对外接口
├── lib/
│   ├── libopencv_*.so # OpenCV 动态库
│   ├── libonnxruntime.so # ONNX Runtime
│   └── libfp_height_sdk.so # SDK核心库
├── models/
│   └── *.onnx         # 模型文件
└── README.md          # 使用说明
```

## 快速开始

### 1. 一键运行（推荐）

```bash
cd example

# 图片模式
./run.sh image test.jpg

# 视频模式
./run.sh video input.mp4 output.mp4

# 摄像头模式
./run.sh camera 0

# 无图形界面环境（无DISPLAY）建议使用 --no-display
# ./run.sh video input.mp4 output.mp4 --no-display
```

### 2. 直接运行可执行文件

```bash
# 设置库路径
export LD_LIBRARY_PATH=$(pwd)/lib:$LD_LIBRARY_PATH

# 运行（无图形界面时加 --no-display）
./example/height_demo --image test.jpg --no-display
./example/height_demo --video input.mp4 -o output.mp4 --no-display
./example/height_demo --camera 0 --no-display
```

## API 使用指南

### 基本用法

```cpp
#include "simple_api.h"

using namespace fp_height_sdk;

int main() {
    // 配置SDK
    SDKConfig config;
    config.yolo_seg_model = "models/yolo26s-seg.onnx";
    config.rtmw3d_model = "models/rtpose.onnx";
    
    // 初始化
    HeightDetector detector;
    detector.initialize(config);
    // 可选：手动指定ROI配置
    detector.loadROIConfig("models/roi_config.json");
    
    // 图片模式
    FrameResult result = detector.processImage("test.jpg");
    
    // 视频模式
    detector.processVideo("input.mp4", callback, "output.mp4");
    
    // 摄像头模式
    detector.processCamera(0, callback);
    
    return 0;
}
```

### 回调函数

```cpp
bool callback(const FrameResult& result, 
              const uint8_t* frame_data,
              int width, int height) {
    // 处理结果
    if (result.driver.status == HeightStatus::TOO_TALL) {
        // 提醒调整座椅
    }
    
    // 返回false停止处理
    return true;
}
```

## 命令行参数

```
Usage: height_demo [OPTIONS]

Modes:
  --image <path>    处理单张图片
  --video <path>    处理视频文件
  --camera <id>     处理摄像头流 (默认: 0)

Options:
  -o, --output <path>  输出路径 (视频模式)
  --json <path>        JSON输出路径 (默认: 自动生成)
  --roi <path>         ROI配置文件
  --seg-model <path>   YOLO分割模型
  --pose-model <path>  RTPose姿态模型
  --no-display         禁用窗口显示
  -h, --help           显示帮助
```

## 身高状态说明

| 状态 | 含义 | 建议 |
|------|------|------|
| NORMAL | 身高正常 | 无需调整 |
| TOO_SHORT | 身高过矮 | 建议升高座椅 |
| TOO_TALL | 身高过高 | 建议降低座椅 |
| UNKNOWN | 未检测到人 | - |

## ROI配置

SDK 会在未显式设置 ROI 时自动尝试加载 `models/roi_config.json`。

ROI配置文件格式 (JSON):

```json
{
  "driver": {
    "x": 0,
    "y": 0,
    "width": 640,
    "height": 480,
    "upper_threshold_y": 100,
    "lower_threshold_y": 300
  },
  "passenger": {
    "x": 640,
    "y": 0,
    "width": 640,
    "height": 480,
    "upper_threshold_y": 100,
    "lower_threshold_y": 300
  }
}
```

## 从源码编译

### 环境要求

- Ubuntu 22.04
- GCC 11.4+
- CMake 3.14+

### 编译步骤

```bash
cd height_detection_sdk
mkdir build && cd build
cmake ..
make -j4

# 打包SDK
make package_sdk
```

## 许可证

MIT License
