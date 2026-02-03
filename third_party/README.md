# 第三方依赖库

本目录包含项目所需的所有第三方依赖库，**无需额外安装**。

## 包含的库

### 1. OpenCV 3.4.16
- **目录**: `opencv-3.4.16/`
- **版本**: 3.4.16
- **用途**: 图像处理、视频读取、可视化
- **大小**: 约 60MB（库文件）

### 2. ONNX Runtime 1.13.1
- **目录**: `onnxruntime-1.13.1/`
- **版本**: 1.13.1
- **用途**: ONNX模型推理
- **大小**: 约 15MB

## 使用方法

### 方式1: 使用项目内的依赖（推荐）✅

编译时指定项目内的依赖路径：

```bash
cd build
cmake -DCMAKE_PREFIX_PATH=$(pwd)/../third_party/opencv-3.4.16 \
      -DONNXRUNTIME_ROOT=$(pwd)/../third_party/onnxruntime-1.13.1 \
      -DBUILD_SHARED=ON \
      ..
make -j4
```

运行时设置库路径：

```bash
export LD_LIBRARY_PATH=$(pwd)/../third_party/opencv-3.4.16/lib:$(pwd)/../third_party/onnxruntime-1.13.1/lib:$LD_LIBRARY_PATH
./example_video input.mp4 output.mp4 ../my_roi_config.json
```

### 方式2: 使用系统安装的依赖

如果您已经在系统中安装了OpenCV和ONNX Runtime，可以：

```bash
cd build
cmake -DCMAKE_PREFIX_PATH=$HOME/mylibs -DBUILD_SHARED=ON ..
make -j4
```

## 目录结构

```
third_party/
├── opencv-3.4.16/
│   ├── include/
│   │   └── opencv2/      # OpenCV头文件
│   └── lib/
│       ├── libopencv_*.so  # OpenCV动态库
│       └── ...
├── onnxruntime-1.13.1/
│   ├── include/
│   │   └── onnxruntime/  # ONNX Runtime头文件
│   └── lib/
│       └── libonnxruntime.so*  # ONNX Runtime动态库
└── README.md             # 本文档
```

## 说明

- 这些库是预编译好的，适用于Linux x86_64平台
- 已在Ubuntu 20.04上测试通过
- 如遇兼容性问题，可按照主目录README_BUILD.md重新编译安装

## 许可证

- **OpenCV**: Apache 2.0 License
- **ONNX Runtime**: MIT License

请遵守各库的许可证条款。
