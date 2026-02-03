/**
 * @file simple_api.h
 * @brief 前排人员身高识别SDK - 对外接口
 * @version 1.0.0
 * 
 * 该SDK用于检测车内前排乘客身高，判断是否需要调整座椅。
 * 支持图片模式、视频模式、摄像头模式三种输入源。
 */

#ifndef FP_HEIGHT_SDK_SIMPLE_API_H
#define FP_HEIGHT_SDK_SIMPLE_API_H

#include <string>
#include <vector>
#include <memory>
#include <functional>

#ifdef _WIN32
    #ifdef FP_HEIGHT_SDK_EXPORTS
        #define FP_SDK_API __declspec(dllexport)
    #else
        #define FP_SDK_API __declspec(dllimport)
    #endif
#else
    #define FP_SDK_API __attribute__((visibility("default")))
#endif

namespace fp_height_sdk {

// ============================================================================
// 枚举定义
// ============================================================================

/**
 * @brief 输入模式
 */
enum class InputMode {
    IMAGE = 0,      ///< 图片模式
    VIDEO = 1,      ///< 视频模式
    CAMERA = 2      ///< 摄像头模式
};

/**
 * @brief 座位类型
 */
enum class SeatPosition {
    DRIVER = 0,     ///< 主驾驶位
    PASSENGER = 1   ///< 副驾驶位
};

/**
 * @brief 身高状态
 */
enum class HeightStatus {
    UNKNOWN = -1,   ///< 未知（未检测到人）
    TOO_SHORT = 0,  ///< 身高过低
    NORMAL = 1,     ///< 身高正常
    TOO_TALL = 2    ///< 身高过高
};

/**
 * @brief 错误码
 */
enum class ErrorCode {
    SUCCESS = 0,
    MODEL_LOAD_FAILED = -1,
    INVALID_INPUT = -2,
    INFERENCE_FAILED = -3,
    FILE_NOT_FOUND = -4,
    CAMERA_OPEN_FAILED = -5,
    NOT_INITIALIZED = -6
};

// ============================================================================
// 数据结构
// ============================================================================

/**
 * @brief 矩形区域
 */
struct Rect {
    int x, y, width, height;
    Rect() : x(0), y(0), width(0), height(0) {}
    Rect(int _x, int _y, int _w, int _h) : x(_x), y(_y), width(_w), height(_h) {}
};

/**
 * @brief 3D关键点
 */
struct Keypoint3D {
    float x, y, z;      ///< 3D坐标
    float confidence;   ///< 置信度
};

/**
 * @brief ROI配置
 */
struct ROIConfig {
    Rect area;              ///< 检测区域
    int upper_threshold_y;  ///< 上阈值Y (身高过高判定线)
    int lower_threshold_y;  ///< 下阈值Y (身高过低判定线)
    
    ROIConfig() : upper_threshold_y(0), lower_threshold_y(0) {}
    
    bool isValid() const {
        return area.width > 0 && area.height > 0 && 
               upper_threshold_y < lower_threshold_y;
    }
};

/**
 * @brief 单人检测结果
 */
struct PersonResult {
    SeatPosition seat;              ///< 座位位置
    HeightStatus status;            ///< 身高状态
    float confidence;               ///< 判定置信度
    bool detected;                  ///< 是否检测到人
    Rect bbox;                      ///< 人体边界框
    std::vector<Keypoint3D> keypoints_3d;  ///< 3D关键点(133个)
    float estimated_height;         ///< 估算身高(米)
    std::string message;            ///< 提示信息
    
    PersonResult() : seat(SeatPosition::DRIVER), status(HeightStatus::UNKNOWN),
                     confidence(0), detected(false), estimated_height(0) {}
};

/**
 * @brief 帧处理结果
 */
struct FrameResult {
    PersonResult driver;        ///< 主驾驶结果
    PersonResult passenger;     ///< 副驾驶结果
    float fps;                  ///< 当前帧率
    float inference_time_ms;    ///< 推理耗时(ms)
    ErrorCode error;            ///< 错误码
    
    FrameResult() : fps(0), inference_time_ms(0), error(ErrorCode::SUCCESS) {}
};

/**
 * @brief SDK配置
 */
struct SDKConfig {
    // 模型路径
    std::string yolo_seg_model;     ///< YOLO分割模型
    std::string yolo_det_model;     ///< YOLO检测模型
    std::string rtmw3d_model;       ///< RTPose关键点模型
    
    // ROI配置
    ROIConfig driver_roi;           ///< 主驾ROI
    ROIConfig passenger_roi;        ///< 副驾ROI
    
    // 推理参数
    int input_width;                ///< 输入宽度
    int input_height;               ///< 输入高度
    float conf_threshold;           ///< 置信度阈值
    float nms_threshold;            ///< NMS阈值
    
    // 硬件配置
    bool use_gpu;                   ///< 是否使用GPU
    int num_threads;                ///< CPU线程数
    
    SDKConfig() : input_width(640), input_height(640),
                  conf_threshold(0.5f), nms_threshold(0.45f),
                  use_gpu(false), num_threads(4) {}
};

// ============================================================================
// 回调函数
// ============================================================================

/**
 * @brief 帧处理回调 (用于视频/摄像头模式)
 * @param result 帧处理结果
 * @param frame_data BGR图像数据指针
 * @param width 图像宽度
 * @param height 图像高度
 * @return false表示停止处理
 */
using FrameCallback = std::function<bool(const FrameResult& result, 
                                         const uint8_t* frame_data,
                                         int width, int height)>;

// ============================================================================
// SDK核心类
// ============================================================================

// 前向声明
class HeightDetectorImpl;

/**
 * @brief 身高检测器
 * 
 * 使用示例:
 * @code
 * SDKConfig config;
 * config.yolo_seg_model = "models/yolo-seg.onnx";
 * config.rtmw3d_model = "models/rtpose.onnx";
 * 
 * HeightDetector detector;
 * detector.initialize(config);
 * 
 * // 图片模式
 * FrameResult result = detector.processImage("test.jpg");
 * 
 * // 视频模式
 * detector.processVideo("test.mp4", callback);
 * 
 * // 摄像头模式
 * detector.processCamera(0, callback);
 * @endcode
 */
class FP_SDK_API HeightDetector {
public:
    HeightDetector();
    ~HeightDetector();
    
    // 禁止拷贝
    HeightDetector(const HeightDetector&) = delete;
    HeightDetector& operator=(const HeightDetector&) = delete;
    
    // ========== 初始化 ==========
    
    /**
     * @brief 初始化SDK
     */
    ErrorCode initialize(const SDKConfig& config);
    
    /**
     * @brief 释放资源
     */
    void release();
    
    /**
     * @brief 检查是否已初始化
     */
    bool isInitialized() const;
    
    // ========== ROI配置 ==========
    
    /**
     * @brief 设置ROI
     */
    ErrorCode setROI(SeatPosition seat, const ROIConfig& roi);
    
    /**
     * @brief 从JSON加载ROI配置
     */
    ErrorCode loadROIConfig(const std::string& json_path);
    
    // ========== 图片模式 ==========
    
    /**
     * @brief 处理单张图片(文件路径)
     */
    FrameResult processImage(const std::string& image_path);
    
    /**
     * @brief 处理单张图片(内存数据)
     * @param data BGR图像数据
     * @param width 宽度
     * @param height 高度
     */
    FrameResult processImage(const uint8_t* data, int width, int height);
    
    // ========== 视频模式 ==========
    
    /**
     * @brief 处理视频文件
     * @param video_path 视频路径
     * @param callback 帧回调函数
     * @param output_path 输出视频路径(可选)
     */
    ErrorCode processVideo(const std::string& video_path,
                          FrameCallback callback,
                          const std::string& output_path = "");
    
    // ========== 摄像头模式 ==========
    
    /**
     * @brief 处理摄像头
     * @param camera_id 摄像头ID
     * @param callback 帧回调函数
     */
    ErrorCode processCamera(int camera_id, FrameCallback callback);
    
    // ========== 可视化 ==========
    
    /**
     * @brief 绘制可视化结果
     * @param input_data 输入BGR图像
     * @param width 宽度
     * @param height 高度
     * @param result 检测结果
     * @param output_data 输出BGR图像(需预分配)
     */
    void drawVisualization(const uint8_t* input_data, int width, int height,
                          const FrameResult& result, uint8_t* output_data);
    
    // ========== 工具函数 ==========
    
    /**
     * @brief 获取SDK版本
     */
    static const char* getVersion();
    
    /**
     * @brief 错误码转字符串
     */
    static const char* errorToString(ErrorCode code);
    
    /**
     * @brief 身高状态转字符串
     */
    static const char* statusToString(HeightStatus status);

    /**
     * @brief 获取模型加载耗时(毫秒)
     */
    float getModelLoadTimeMs() const;

private:
    std::unique_ptr<HeightDetectorImpl> impl_;
};

// ============================================================================
// 便捷函数 (C风格接口，便于跨语言调用)
// ============================================================================

extern "C" {

/**
 * @brief 创建检测器实例
 */
FP_SDK_API void* fp_create_detector();

/**
 * @brief 销毁检测器实例
 */
FP_SDK_API void fp_destroy_detector(void* detector);

/**
 * @brief 初始化检测器
 */
FP_SDK_API int fp_initialize(void* detector, 
                             const char* yolo_seg_model,
                             const char* rtmw3d_model,
                             const char* roi_config);

/**
 * @brief 处理单张图片
 */
FP_SDK_API int fp_process_image(void* detector,
                                const char* image_path,
                                int* driver_status,
                                int* passenger_status);

}  // extern "C"

}  // namespace fp_height_sdk

#endif  // FP_HEIGHT_SDK_SIMPLE_API_H
