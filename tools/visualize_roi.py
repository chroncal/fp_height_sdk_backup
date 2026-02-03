#!/usr/bin/env python3
"""
ROI配置可视化工具
在图像上绘制ROI区域，保存为新图像用于验证
"""

import cv2
import json
import sys

def visualize_roi(image_path, config_path, output_path="roi_visualization.jpg"):
    """
    在图像上可视化ROI配置
    
    Args:
        image_path: 输入图像路径
        config_path: ROI配置JSON文件路径
        output_path: 输出可视化图像路径
    """
    # 读取图像
    img = cv2.imread(image_path)
    if img is None:
        print(f"错误: 无法读取图像 {image_path}")
        return False
    
    # 读取配置
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # 绘制函数
    def draw_roi(img, roi, color, label):
        x, y = roi['x'], roi['y']
        w, h = roi['width'], roi['height']
        
        # 绘制检测区域
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 3)
        
        # 绘制上阈值线（绿色）
        upper_y = roi['upper_threshold_y']
        cv2.line(img, (x, upper_y), (x + w, upper_y), (0, 255, 0), 2)
        cv2.putText(img, "Upper", (x + 5, upper_y - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # 绘制下阈值线（红色）
        lower_y = roi['lower_threshold_y']
        cv2.line(img, (x, lower_y), (x + w, lower_y), (0, 0, 255), 2)
        cv2.putText(img, "Lower", (x + 5, lower_y + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # 绘制肩膀参考线（黄色虚线）
        shoulder_y = roi.get('shoulder_reference_y', (upper_y + lower_y) // 2)
        for i in range(x, x + w, 20):
            cv2.line(img, (i, shoulder_y), (min(i + 10, x + w), shoulder_y),
                    (0, 255, 255), 1)
        
        # 标签
        cv2.putText(img, label, (x, y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    
    # 绘制驾驶员和副驾驶ROI
    draw_roi(img, config['driver'], (255, 0, 0), "DRIVER")  # 蓝色
    draw_roi(img, config['passenger'], (255, 255, 0), "PASSENGER")  # 青色
    
    # 添加说明文本
    info_y = 30
    cv2.rectangle(img, (0, 0), (img.shape[1], 60), (0, 0, 0), -1)
    cv2.putText(img, "ROI Configuration Visualization", (10, info_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(img, f"Size: {img.shape[1]}x{img.shape[0]}", (10, info_y + 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    # 保存图像
    cv2.imwrite(output_path, img)
    print(f"✅ 可视化图像已保存到: {output_path}")
    print(f"   图像尺寸: {img.shape[1]}x{img.shape[0]}")
    
    return True

def main():
    if len(sys.argv) < 3:
        print("用法: python3 visualize_roi.py <image_path> <config.json> [output.jpg]")
        print("示例: python3 visualize_roi.py reference_frame.jpg roi_config.json result.jpg")
        return
    
    image_path = sys.argv[1]
    config_path = sys.argv[2]
    output_path = sys.argv[3] if len(sys.argv) > 3 else "roi_visualization.jpg"
    
    visualize_roi(image_path, config_path, output_path)

if __name__ == "__main__":
    main()
