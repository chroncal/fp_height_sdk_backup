#!/usr/bin/env python3
"""
ROI配置生成工具（无需图形界面）
用于生成height_detection_sdk的ROI配置文件
"""

import json
import sys

def create_roi_config(image_width=1280, image_height=720):
    """
    创建ROI配置
    
    参数说明：
    - detection_area: 检测区域 [x, y, width, height]
    - upper_threshold_y: 上阈值线的Y坐标（判断"太高"）
    - lower_threshold_y: 下阈值线的Y坐标（判断"太矮"）
    - shoulder_reference_y: 肩膀参考Y坐标
    
    坐标系：左上角为(0,0)，向右X增大，向下Y增大
    """
    
    print(f"图像尺寸: {image_width} x {image_height}")
    print("\n正在生成ROI配置...\n")
    
    # 驾驶员侧（右侧）- 扩大ROI区域，包含完整的头部
    driver_x = int(image_width * 0.52)  # 距左边52%
    driver_y = int(image_height * 0.22)   # 距顶部22%（从15%降低）
    driver_width = int(image_width * 0.35)  # 宽度35%
    driver_height = int(image_height * 0.55)  # 调整高度保持底边不变
    
    driver_upper = int(image_height * 0.30)  # 上阈值
    driver_lower = int(image_height * 0.65)  # 下阈值
    driver_shoulder = int(image_height * 0.50)  # 肩膀参考
    
    # 副驾驶侧（左侧）
    passenger_x = int(image_width * 0.13)  # 距左边13%
    passenger_y = int(image_height * 0.22)  # 距顶部22%（从15%降低）
    passenger_width = int(image_width * 0.35)
    passenger_height = int(image_height * 0.55)  # 调整高度保持底边不变
    
    passenger_upper = int(image_height * 0.30)
    passenger_lower = int(image_height * 0.65)
    passenger_shoulder = int(image_height * 0.50)
    
    config = {
        "driver": {
            "x": driver_x,
            "y": driver_y,
            "width": driver_width,
            "height": driver_height,
            "upper_threshold_y": driver_upper,
            "lower_threshold_y": driver_lower,
            "shoulder_reference_y": driver_shoulder
        },
        "passenger": {
            "x": passenger_x,
            "y": passenger_y,
            "width": passenger_width,
            "height": passenger_height,
            "upper_threshold_y": passenger_upper,
            "lower_threshold_y": passenger_lower,
            "shoulder_reference_y": passenger_shoulder
        }
    }
    
    return config

def print_roi_info(config):
    """打印ROI配置信息"""
    print("=" * 60)
    print("ROI 配置详情")
    print("=" * 60)
    
    for seat in ["driver", "passenger"]:
        roi = config[seat]
        print(f"\n【{seat.upper()}】")
        print(f"  检测区域:")
        print(f"    左上角: ({roi['x']}, {roi['y']})")
        print(f"    右下角: ({roi['x'] + roi['width']}, {roi['y'] + roi['height']})")
        print(f"    尺寸: {roi['width']} x {roi['height']}")
        print(f"  阈值线:")
        print(f"    上阈值 Y = {roi['upper_threshold_y']} (判断太高)")
        print(f"    下阈值 Y = {roi['lower_threshold_y']} (判断太矮)")
        print(f"    肩膀参考 Y = {roi['shoulder_reference_y']}")
    
    print("\n" + "=" * 60)

def save_config(config, output_path):
    """保存配置到JSON文件"""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2)
    print(f"\n✅ 配置已保存到: {output_path}\n")

def interactive_create():
    """交互式创建配置"""
    print("=" * 60)
    print("ROI 配置生成工具")
    print("=" * 60)
    
    # 输入图像尺寸
    width = input(f"\n输入图像宽度 [默认: 1280]: ").strip()
    width = int(width) if width else 1280
    
    height = input(f"输入图像高度 [默认: 720]: ").strip()
    height = int(height) if height else 720
    
    # 生成配置
    config = create_roi_config(width, height)
    
    # 询问是否需要自定义
    print("\n是否要自定义ROI参数？")
    print("  1) 使用默认配置（推荐）")
    print("  2) 手动输入坐标")
    choice = input("选择 [1]: ").strip()
    
    if choice == "2":
        print("\n请为【驾驶员侧】输入参数：")
        for key in ["x", "y", "width", "height", "upper_threshold_y", "lower_threshold_y"]:
            val = input(f"  {key} [当前: {config['driver'][key]}]: ").strip()
            if val:
                config['driver'][key] = int(val)
        
        print("\n请为【副驾驶侧】输入参数：")
        for key in ["x", "y", "width", "height", "upper_threshold_y", "lower_threshold_y"]:
            val = input(f"  {key} [当前: {config['passenger'][key]}]: ").strip()
            if val:
                config['passenger'][key] = int(val)
    
    # 显示配置
    print_roi_info(config)
    
    # 保存
    output = input("\n保存路径 [roi_config.json]: ").strip()
    output = output if output else "roi_config.json"
    
    save_config(config, output)
    
    return config

def main():
    if len(sys.argv) > 1 and sys.argv[1] in ["-h", "--help"]:
        print("用法:")
        print("  python3 create_roi_config.py              # 交互式创建")
        print("  python3 create_roi_config.py 1920 1080    # 指定尺寸创建")
        print("  python3 create_roi_config.py 1920 1080 output.json  # 指定输出文件")
        return
    
    if len(sys.argv) >= 3:
        # 命令行模式
        width = int(sys.argv[1])
        height = int(sys.argv[2])
        output = sys.argv[3] if len(sys.argv) > 3 else "roi_config.json"
        
        config = create_roi_config(width, height)
        print_roi_info(config)
        save_config(config, output)
    else:
        # 交互式模式
        interactive_create()

if __name__ == "__main__":
    main()
