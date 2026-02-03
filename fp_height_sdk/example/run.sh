#!/bin/bash
# ============================================================================
# 前排人员身高检测SDK - 一键运行脚本
# ============================================================================
# 
# 使用方法:
#   ./run.sh image <image_path>              # 图片模式
#   ./run.sh video <video_path> [output]     # 视频模式
#   ./run.sh camera [camera_id]              # 摄像头模式
#   ./run.sh build                           # 编译示例程序
#
# 示例:
#   ./run.sh image test.jpg
#   ./run.sh video input.mp4 output.mp4
#   ./run.sh camera 0
#
# ============================================================================

set -e

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDK_DIR="$(dirname "$SCRIPT_DIR")"

# 设置库路径
export LD_LIBRARY_PATH="${SDK_DIR}/lib:$LD_LIBRARY_PATH"

# 可执行文件路径
DEMO_BIN="${SCRIPT_DIR}/height_demo"

# 编译函数
build_demo() {
    echo "=== Building height_demo ==="
    
    # 检查SDK头文件和库
    if [ ! -f "${SDK_DIR}/include/simple_api.h" ]; then
        echo "Error: SDK header not found at ${SDK_DIR}/include/simple_api.h"
        exit 1
    fi
    
    if [ ! -f "${SDK_DIR}/lib/libfp_height_sdk.so" ]; then
        if ls "${SDK_DIR}/lib/libfp_height_sdk.so."* >/dev/null 2>&1; then
            first_lib=$(ls "${SDK_DIR}/lib/libfp_height_sdk.so."* | head -n 1)
            ln -sf "$(basename "$first_lib")" "${SDK_DIR}/lib/libfp_height_sdk.so"
            ln -sf "$(basename "$first_lib")" "${SDK_DIR}/lib/libfp_height_sdk.so.1"
        else
            echo "Error: SDK library not found at ${SDK_DIR}/lib/libfp_height_sdk.so"
            exit 1
        fi
    fi
    
    # 编译
    g++ -std=c++17 -O2 \
        -I"${SDK_DIR}/include" \
        -L"${SDK_DIR}/lib" \
        -o "${DEMO_BIN}" \
        "${SCRIPT_DIR}/main.cc" \
        -lfp_height_sdk \
        -lopencv_core -lopencv_imgcodecs -lopencv_imgproc \
        -lopencv_highgui -lopencv_videoio \
        -Wl,-rpath,"${SDK_DIR}/lib"
    
    echo "Build successful: ${DEMO_BIN}"
}

# 检查可执行文件
check_demo() {
    if [ ! -f "${DEMO_BIN}" ]; then
        echo "Demo not found, building..."
        build_demo
    fi
}

# 打印帮助
print_help() {
    echo "Usage: $0 <mode> [options]"
    echo ""
    echo "Modes:"
    echo "  image <path>           Process single image"
    echo "  video <path> [output]  Process video file"
    echo "  camera [id]            Process camera stream (default id: 0)"
    echo "  build                  Build the demo program"
    echo "  help                   Show this help"
    echo ""
    echo "Examples:"
    echo "  $0 image test.jpg"
    echo "  $0 video input.mp4 output.mp4"
    echo "  $0 camera 0"
}

# 主逻辑
NO_DISPLAY_FLAG=""
if [ -z "$DISPLAY" ]; then
    NO_DISPLAY_FLAG="--no-display"
fi
case "${1:-help}" in
    image)
        if [ -z "$2" ]; then
            echo "Error: Please specify image path"
            echo "Usage: $0 image <image_path>"
            exit 1
        fi
        check_demo
        echo "=== Processing Image ==="
        "${DEMO_BIN}" --image "$2" ${3:+-o "$3"} ${NO_DISPLAY_FLAG} \
            --seg-model "${SDK_DIR}/models/yolo26s-seg.onnx" \
            --pose-model "${SDK_DIR}/models/rtpose.onnx" \
            --roi "${SDK_DIR}/models/roi_config.json"
        ;;
        
    video)
        if [ -z "$2" ]; then
            echo "Error: Please specify video path"
            echo "Usage: $0 video <video_path> [output_path]"
            exit 1
        fi
        check_demo
        echo "=== Processing Video ==="
        "${DEMO_BIN}" --video "$2" ${3:+-o "$3"} ${NO_DISPLAY_FLAG} \
            --seg-model "${SDK_DIR}/models/yolo26s-seg.onnx" \
            --pose-model "${SDK_DIR}/models/rtpose.onnx" \
            --roi "${SDK_DIR}/models/roi_config.json"
        ;;
        
    camera|cam)
        check_demo
        CAMERA_ID="${2:-0}"
        echo "=== Processing Camera $CAMERA_ID ==="
        "${DEMO_BIN}" --camera "$CAMERA_ID" ${NO_DISPLAY_FLAG} \
            --seg-model "${SDK_DIR}/models/yolo26s-seg.onnx" \
            --pose-model "${SDK_DIR}/models/rtpose.onnx" \
            --roi "${SDK_DIR}/models/roi_config.json"
        ;;
        
    build)
        build_demo
        ;;
        
    help|--help|-h)
        print_help
        ;;
        
    *)
        echo "Unknown mode: $1"
        print_help
        exit 1
        ;;
esac
