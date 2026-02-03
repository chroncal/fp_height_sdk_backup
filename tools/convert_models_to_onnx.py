#!/usr/bin/env python3
"""
将 PyTorch 模型转换为 ONNX 格式
"""
import os
import sys
import argparse
import torch


def convert_yolo_to_onnx(pt_path, onnx_path):
    """转换 YOLO 模型为 ONNX"""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("错误: 未安装 ultralytics 库")
        print("请运行: pip install ultralytics")
        return False
    
    print(f"正在转换 YOLO 模型: {pt_path}")
    model = YOLO(pt_path)
    
    # 导出为 ONNX
    model.export(
        format='onnx',
        dynamic=False,
        simplify=True,
        opset=11,
        imgsz=640  # 输入尺寸
    )
    
    # ultralytics 会自动生成同名的 .onnx 文件
    auto_onnx_path = pt_path.replace('.pt', '.onnx')
    if os.path.exists(auto_onnx_path):
        if auto_onnx_path != onnx_path:
            os.rename(auto_onnx_path, onnx_path)
        print(f"✓ YOLO 模型已转换: {onnx_path}")
        return True
    else:
        print(f"✗ 转换失败，未找到输出文件")
        return False


def convert_rtmw3d_to_onnx(pth_path, onnx_path):
    """转换 RTMW3D 模型为 ONNX"""
    print(f"正在转换 RTMW3D 模型: {pth_path}")
    
    # 尝试使用 mmpose 导出
    try:
        from mmpose.apis import init_model
        from mmdeploy.apis import torch2onnx
        print("使用 mmpose + mmdeploy 进行转换...")
        # 这需要配置文件，稍后处理
        print("警告: RTMW3D 模型转换需要配置文件，暂不支持自动转换")
        return False
    except ImportError:
        pass
    
    # 通用 PyTorch 导出方法（需要模型架构定义）
    print("警告: RTMW3D 模型转换需要模型架构定义")
    print("建议:")
    print("1. 如果有 mmpose 环境，使用官方导出工具")
    print("2. 或者使用已经导出好的 ONNX 模型文件")
    print("3. 参考: https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose")
    return False


def main():
    parser = argparse.ArgumentParser(description='将 PyTorch 模型转换为 ONNX')
    parser.add_argument('--yolo', type=str, help='YOLO .pt 模型路径')
    parser.add_argument('--rtmw3d', type=str, help='RTMW3D .pth 模型路径')
    parser.add_argument('--output-dir', type=str, 
                       default='../models',
                       help='输出目录 (默认: ../models)')
    args = parser.parse_args()
    
    if not args.yolo and not args.rtmw3d:
        print("请指定至少一个模型文件")
        parser.print_help()
        return 1
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    success = True
    
    # 转换 YOLO
    if args.yolo:
        if not os.path.exists(args.yolo):
            print(f"错误: 找不到文件 {args.yolo}")
            success = False
        else:
            onnx_path = os.path.join(args.output_dir, 'yolo26s-seg.onnx')
            if not convert_yolo_to_onnx(args.yolo, onnx_path):
                success = False
    
    # 转换 RTMW3D
    if args.rtmw3d:
        if not os.path.exists(args.rtmw3d):
            print(f"错误: 找不到文件 {args.rtmw3d}")
            success = False
        else:
            onnx_path = os.path.join(args.output_dir, 'rtmw3d.onnx')
            if not convert_rtmw3d_to_onnx(args.rtmw3d, onnx_path):
                success = False
    
    if success:
        print("\n✓ 所有模型转换完成")
        print(f"输出目录: {os.path.abspath(args.output_dir)}")
        return 0
    else:
        print("\n✗ 部分模型转换失败")
        return 1


if __name__ == '__main__':
    sys.exit(main())
