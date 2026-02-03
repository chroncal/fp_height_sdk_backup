# Models Directory

请将以下ONNX模型文件放入此目录：

## 必需模型

### 1. YOLOv8 分割模型
- 文件名: `yolov8n-seg.onnx`
- 用途: 人体检测与分割
- 导出方法:
  ```python
  from ultralytics import YOLO
  model = YOLO('yolov8n-seg.pt')
  model.export(format='onnx', opset=12, simplify=True, dynamic=False)
  ```

### 2. RTPose 关键点模型
- 文件名: `rtpose.onnx`
- 用途: 人体关键点检测（17点COCO格式）
- 来源: MMPose RTMPose
- 导出方法:
  ```bash
  # 使用MMPose工具
  python tools/deployment/pytorch2onnx.py \
      configs/body_2d_keypoint/rtmpose/coco/rtmpose-m_8xb256-420e_coco-256x192.py \
      --checkpoint rtmpose-m.pth \
      --output-file rtpose.onnx \
      --opset-version 12
  ```

## 可选模型

### 3. YOLO 检测模型（仅检测，无分割）
- 文件名: `yolov8n.onnx`
- 用途: 当不需要分割掩码时使用

## 模型下载链接

- YOLOv8: https://github.com/ultralytics/ultralytics
- RTMPose: https://github.com/open-mmlab/mmpose

## 注意事项

1. ONNX opset 版本建议使用 11 或 12，以兼容 OpenCV 3.4.16
2. 导出时建议使用 `simplify=True` 优化模型
3. 建议固定输入尺寸 (dynamic=False) 以获得更好的推理性能
