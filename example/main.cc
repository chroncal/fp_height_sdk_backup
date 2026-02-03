/**
 * @file main.cc
 * @brief 前排人员身高检测SDK示例程序
 * 
 * 支持三种运行模式:
 *   --image <path>    图片模式
 *   --video <path>    视频模式  
 *   --camera <id>     摄像头模式
 * 
 * 示例:
 *   ./height_demo --image test.jpg
 *   ./height_demo --video input.mp4 -o output.mp4
 *   ./height_demo --camera 0
 */

#include <iostream>
#include <string>
#include <fstream>
#include <sstream>
#include <chrono>
#include <opencv2/opencv.hpp>
#include "simple_api.h"

using namespace fp_height_sdk;

// ============================================================================
// 命令行参数解析
// ============================================================================
struct Args {
    InputMode mode = InputMode::IMAGE;
    std::string input_path;
    std::string output_path;
    std::string json_path;
    std::string roi_config = "models/roi_config.json";
    std::string seg_model = "models/yolo26s-seg.onnx";
    std::string pose_model = "models/rtpose.onnx";
    int camera_id = 0;
    bool show_window = true;
};

void printUsage(const char* prog) {
    std::cout << "Usage: " << prog << " [OPTIONS]\n\n"
              << "Modes:\n"
              << "  --image <path>    Process single image\n"
              << "  --video <path>    Process video file\n"
              << "  --camera <id>     Process camera stream (default: 0)\n\n"
              << "Options:\n"
              << "  -o, --output <path>  Output path (for video mode)\n"
              << "  --json <path>        Output JSON path (default: auto)\n"
              << "  --roi <path>         ROI config file (default: models/roi_config.json)\n"
              << "  --seg-model <path>   YOLO segmentation model\n"
              << "  --pose-model <path>  RTPose model\n"
              << "  --no-display         Disable window display\n"
              << "  -h, --help           Show this help\n\n"
              << "Examples:\n"
              << "  " << prog << " --image test.jpg\n"
              << "  " << prog << " --video input.mp4 -o output.mp4\n"
              << "  " << prog << " --camera 0\n";
}

bool parseArgs(int argc, char* argv[], Args& args) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        
        if (arg == "--image" && i + 1 < argc) {
            args.mode = InputMode::IMAGE;
            args.input_path = argv[++i];
        } else if (arg == "--video" && i + 1 < argc) {
            args.mode = InputMode::VIDEO;
            args.input_path = argv[++i];
        } else if (arg == "--camera") {
            args.mode = InputMode::CAMERA;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                args.camera_id = std::atoi(argv[++i]);
            }
        } else if ((arg == "-o" || arg == "--output") && i + 1 < argc) {
            args.output_path = argv[++i];
        } else if (arg == "--json" && i + 1 < argc) {
            args.json_path = argv[++i];
        } else if (arg == "--roi" && i + 1 < argc) {
            args.roi_config = argv[++i];
        } else if (arg == "--seg-model" && i + 1 < argc) {
            args.seg_model = argv[++i];
        } else if (arg == "--pose-model" && i + 1 < argc) {
            args.pose_model = argv[++i];
        } else if (arg == "--no-display") {
            args.show_window = false;
        } else if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return false;
        }
    }
    
    // 验证参数
    if (args.mode != InputMode::CAMERA && args.input_path.empty()) {
        std::cerr << "Error: No input specified. Use --help for usage.\n";
        return false;
    }
    
    return true;
}

// ============================================================================
// JSON输出辅助
// ============================================================================
std::string statusToZh(HeightStatus status) {
    switch (status) {
        case HeightStatus::TOO_SHORT: return "过矮";
        case HeightStatus::TOO_TALL: return "过高";
        case HeightStatus::NORMAL: return "正常";
        default: return "未知";
    }
}

std::string getBaseName(const std::string& path) {
    size_t pos = path.find_last_of("/\\");
    return (pos == std::string::npos) ? path : path.substr(pos + 1);
}

class JsonArrayWriter {
public:
    explicit JsonArrayWriter(const std::string& path) : first_(true) {
        if (!path.empty()) {
            out_.open(path, std::ios::out | std::ios::trunc);
            if (out_.is_open()) {
                out_ << "[\n";
            }
        }
    }

    ~JsonArrayWriter() {
        close();
    }

    bool isOpen() const {
        return out_.is_open();
    }

    void writeObject(const std::string& obj) {
        if (!out_.is_open()) return;
        if (!first_) {
            out_ << ",\n";
        }
        out_ << obj;
        first_ = false;
    }

    void close() {
        if (out_.is_open()) {
            out_ << "\n]\n";
            out_.close();
        }
    }

private:
    std::ofstream out_;
    bool first_;
};

// ============================================================================
// 回调函数
// ============================================================================
bool displayCallback(const FrameResult& result, 
                    const uint8_t* frame_data,
                    int width, int height,
                    bool show_window) {
    // 打印结果
    static int frame_count = 0;
    if (++frame_count % 30 == 0) {
        std::cout << "[Frame " << frame_count << "] "
                  << "FPS: " << std::fixed << std::setprecision(1) << result.fps
                  << " | Driver: " << HeightDetector::statusToString(result.driver.status)
                  << " | Passenger: " << HeightDetector::statusToString(result.passenger.status)
                  << std::endl;
    }
    
    // 显示窗口
    if (show_window) {
        cv::Mat vis(height, width, CV_8UC3, const_cast<uint8_t*>(frame_data));
        cv::imshow("Height Detection", vis);
        int key = cv::waitKey(1);
        if (key == 'q' || key == 27) {  // q or ESC
            return false;
        }
    }
    
    return true;
}

// ============================================================================
// 主函数
// ============================================================================
int main(int argc, char* argv[]) {
    std::cout << "=== Front Passenger Height Detection SDK ===\n"
              << "Version: " << HeightDetector::getVersion() << "\n\n";
    
    // 解析参数
    Args args;
    if (!parseArgs(argc, argv, args)) {
        return 1;
    }
    
    // 配置SDK
    SDKConfig config;
    config.yolo_seg_model = args.seg_model;
    config.rtmw3d_model = args.pose_model;
    config.num_threads = 4;
    config.use_gpu = false;
    
    // 初始化SDK
    HeightDetector detector;
    std::cout << "Initializing SDK...\n";
    
    ErrorCode err = detector.initialize(config);
    if (err != ErrorCode::SUCCESS) {
        std::cerr << "Error: " << HeightDetector::errorToString(err) << std::endl;
        return 1;
    }
    
    // 加载ROI配置
    if (!args.roi_config.empty()) {
        detector.loadROIConfig(args.roi_config);
    }
    
    std::cout << "SDK initialized successfully.\n\n";

    // JSON输出路径默认值
    if (args.json_path.empty()) {
        if (args.mode == InputMode::IMAGE) {
            args.json_path = args.input_path + ".json";
        } else if (!args.output_path.empty()) {
            args.json_path = args.output_path + ".json";
        } else if (!args.input_path.empty()) {
            args.json_path = args.input_path + ".json";
        } else {
            args.json_path = "output.json";
        }
    }
    
    // 根据模式运行
    switch (args.mode) {
        case InputMode::IMAGE: {
            std::cout << "Processing image: " << args.input_path << "\n";
            
            FrameResult result = detector.processImage(args.input_path);
            
            if (result.error != ErrorCode::SUCCESS) {
                std::cerr << "Error: " << HeightDetector::errorToString(result.error) << std::endl;
                return 1;
            }
            
            // 打印结果
            std::cout << "\n=== Results ===\n"
                      << "Driver:    " << HeightDetector::statusToString(result.driver.status);
            if (result.driver.detected) {
                std::cout << " (conf: " << result.driver.confidence << ")";
            }
            std::cout << "\nPassenger: " << HeightDetector::statusToString(result.passenger.status);
            if (result.passenger.detected) {
                std::cout << " (conf: " << result.passenger.confidence << ")";
            }
            std::cout << "\nInference time: " << result.inference_time_ms << " ms\n";
            
            // 显示/保存结果
            cv::Mat img = cv::imread(args.input_path);
            if (!img.empty()) {
                cv::Mat vis = img.clone();
                detector.drawVisualization(img.data, img.cols, img.rows, result, vis.data);
                
                if (args.show_window) {
                    cv::imshow("Height Detection Result", vis);
                    std::cout << "\nPress any key to exit...\n";
                    cv::waitKey(0);
                }
                
                if (!args.output_path.empty()) {
                    cv::imwrite(args.output_path, vis);
                    std::cout << "Result saved to: " << args.output_path << "\n";
                }
            }

            // 输出JSON
            std::ofstream json_out(args.json_path, std::ios::out | std::ios::trunc);
            if (json_out.is_open()) {
                json_out << "{\n";
                json_out << "  \"image_name\": \"" << getBaseName(args.input_path) << "\",\n";
                json_out << "  \"driver_has_person\": " << (result.driver.detected ? "true" : "false") << ",\n";
                json_out << "  \"driver_status\": \"" << statusToZh(result.driver.status) << "\",\n";
                json_out << "  \"passenger_has_person\": " << (result.passenger.detected ? "true" : "false") << ",\n";
                json_out << "  \"passenger_status\": \"" << statusToZh(result.passenger.status) << "\",\n";
                json_out << "  \"model_load_time_ms\": " << detector.getModelLoadTimeMs() << ",\n";
                json_out << "  \"inference_time_ms\": " << result.inference_time_ms << "\n";
                json_out << "}\n";
                std::cout << "JSON saved to: " << args.json_path << "\n";
            }
            break;
        }
        
        case InputMode::VIDEO: {
            std::cout << "Processing video: " << args.input_path << "\n";
            if (!args.output_path.empty()) {
                std::cout << "Output: " << args.output_path << "\n";
            }
            std::cout << "Press 'q' to quit...\n\n";

            JsonArrayWriter json_writer(args.json_path);
            auto callback = [&args, &json_writer, &detector](const FrameResult& result,
                                   const uint8_t* frame_data,
                                   int width, int height) {
                if (json_writer.isOpen()) {
                    auto ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch()).count();
                    std::ostringstream oss;
                    oss << "  {\"timestamp_ms\":" << ts_ms
                        << ",\"frame_time_ms\":" << result.inference_time_ms
                        << ",\"driver_has_person\":" << (result.driver.detected ? "true" : "false")
                        << ",\"driver_status\":\"" << statusToZh(result.driver.status) << "\""
                        << ",\"passenger_has_person\":" << (result.passenger.detected ? "true" : "false")
                        << ",\"passenger_status\":\"" << statusToZh(result.passenger.status) << "\""
                        << ",\"model_load_time_ms\":" << detector.getModelLoadTimeMs()
                        << ",\"inference_time_ms\":" << result.inference_time_ms
                        << "}";
                    json_writer.writeObject(oss.str());
                }
                return displayCallback(result, frame_data, width, height, args.show_window);
            };
            
            err = detector.processVideo(args.input_path, callback, args.output_path);
            
            if (err != ErrorCode::SUCCESS) {
                std::cerr << "Error: " << HeightDetector::errorToString(err) << std::endl;
                return 1;
            }
            
            std::cout << "\nVideo processing completed.\n";
            break;
        }
        
        case InputMode::CAMERA: {
            std::cout << "Opening camera " << args.camera_id << "...\n";
            std::cout << "Press 'q' to quit...\n\n";

            JsonArrayWriter json_writer(args.json_path);
            auto callback = [&args, &json_writer, &detector](const FrameResult& result,
                                   const uint8_t* frame_data,
                                   int width, int height) {
                if (json_writer.isOpen()) {
                    auto ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch()).count();
                    std::ostringstream oss;
                    oss << "  {\"timestamp_ms\":" << ts_ms
                        << ",\"frame_time_ms\":" << result.inference_time_ms
                        << ",\"driver_has_person\":" << (result.driver.detected ? "true" : "false")
                        << ",\"driver_status\":\"" << statusToZh(result.driver.status) << "\""
                        << ",\"passenger_has_person\":" << (result.passenger.detected ? "true" : "false")
                        << ",\"passenger_status\":\"" << statusToZh(result.passenger.status) << "\""
                        << ",\"model_load_time_ms\":" << detector.getModelLoadTimeMs()
                        << ",\"inference_time_ms\":" << result.inference_time_ms
                        << "}";
                    json_writer.writeObject(oss.str());
                }
                return displayCallback(result, frame_data, width, height, args.show_window);
            };
            
            err = detector.processCamera(args.camera_id, callback);
            
            if (err != ErrorCode::SUCCESS) {
                std::cerr << "Error: " << HeightDetector::errorToString(err) << std::endl;
                return 1;
            }
            break;
        }
    }
    
    detector.release();
    cv::destroyAllWindows();
    
    return 0;
}
