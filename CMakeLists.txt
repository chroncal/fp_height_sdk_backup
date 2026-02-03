# ============================================================================
# 前排人员身高识别SDK - CMakeLists.txt
# ============================================================================
cmake_minimum_required(VERSION 3.14)
project(fp_height_sdk VERSION 1.0.0 LANGUAGES CXX)

# ============================================================================
# 编译选项
# ============================================================================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

# ============================================================================
# 路径定义
# ============================================================================
set(THIRD_PARTY_DIR ${CMAKE_SOURCE_DIR}/third_party)
set(OPENCV_ROOT ${THIRD_PARTY_DIR}/opencv-3.4.16)
set(ONNXRT_ROOT ${THIRD_PARTY_DIR}/onnxruntime-1.13.1)

# ============================================================================
# OpenCV 3.4.16 (手动配置，无cmake文件)
# ============================================================================
set(OpenCV_INCLUDE_DIRS ${OPENCV_ROOT}/include)
set(OpenCV_LIB_DIR ${OPENCV_ROOT}/lib)

# 查找所有OpenCV库
file(GLOB OpenCV_LIBS "${OpenCV_LIB_DIR}/libopencv_*.so")

if(NOT OpenCV_LIBS)
    message(FATAL_ERROR "OpenCV libraries not found in ${OpenCV_LIB_DIR}")
endif()

message(STATUS "OpenCV include: ${OpenCV_INCLUDE_DIRS}")
message(STATUS "OpenCV libs: ${OpenCV_LIBS}")

# ============================================================================
# ONNX Runtime 1.13.1
# ============================================================================
set(ONNXRT_INCLUDE_DIRS ${ONNXRT_ROOT}/include)
set(ONNXRT_LIB_DIR ${ONNXRT_ROOT}/lib)
set(ONNXRT_LIBRARY ${ONNXRT_LIB_DIR}/libonnxruntime.so)

if(NOT EXISTS ${ONNXRT_LIBRARY})
    # 尝试从opencv lib目录查找(有时会放在一起)
    set(ONNXRT_LIBRARY ${OpenCV_LIB_DIR}/libonnxruntime.so)
endif()

if(NOT EXISTS ${ONNXRT_LIBRARY})
    message(FATAL_ERROR "ONNX Runtime library not found")
endif()

message(STATUS "ONNX Runtime: ${ONNXRT_LIBRARY}")

# ============================================================================
# Threads
# ============================================================================
find_package(Threads REQUIRED)

# ============================================================================
# SDK 源文件
# ============================================================================
set(SDK_SOURCES
    src/simple_api.cpp
    src/onnx_inference.cpp
    src/height_algorithm.cpp
    src/pipeline.cpp
)

set(SDK_HEADERS
    include/simple_api.h
)

# ============================================================================
# 构建 SDK 动态库
# ============================================================================
add_library(fp_height_sdk SHARED ${SDK_SOURCES})

target_include_directories(fp_height_sdk
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${OpenCV_INCLUDE_DIRS}
        ${ONNXRT_INCLUDE_DIRS}
)

target_link_libraries(fp_height_sdk
    PUBLIC
        ${OpenCV_LIBS}
        ${ONNXRT_LIBRARY}
        Threads::Threads
)

set_target_properties(fp_height_sdk PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 1
    OUTPUT_NAME fp_height_sdk
)

# ============================================================================
# 示例程序 (单一入口 main.cc)
# ============================================================================
add_executable(height_demo example/main.cc)

target_include_directories(height_demo PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(height_demo PRIVATE
    fp_height_sdk
    ${OpenCV_LIBS}
)

# ============================================================================
# 安装与打包配置
# ============================================================================
set(SDK_OUTPUT_DIR ${CMAKE_SOURCE_DIR}/fp_height_sdk)

# 安装目标
install(TARGETS fp_height_sdk
    LIBRARY DESTINATION ${SDK_OUTPUT_DIR}/lib
)

install(FILES ${SDK_HEADERS}
    DESTINATION ${SDK_OUTPUT_DIR}/include
)

# 自定义打包命令
add_custom_target(package_sdk
    COMMAND ${CMAKE_COMMAND} -E make_directory ${SDK_OUTPUT_DIR}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${SDK_OUTPUT_DIR}/include
    COMMAND ${CMAKE_COMMAND} -E make_directory ${SDK_OUTPUT_DIR}/include/opencv2
    COMMAND ${CMAKE_COMMAND} -E make_directory ${SDK_OUTPUT_DIR}/lib
    COMMAND ${CMAKE_COMMAND} -E make_directory ${SDK_OUTPUT_DIR}/models
    COMMAND ${CMAKE_COMMAND} -E make_directory ${SDK_OUTPUT_DIR}/example
    
        # 复制SDK库
        COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:fp_height_sdk> ${SDK_OUTPUT_DIR}/lib/
        COMMAND ${CMAKE_COMMAND} -E create_symlink
            $<TARGET_FILE_NAME:fp_height_sdk>
            ${SDK_OUTPUT_DIR}/lib/libfp_height_sdk.so
            COMMAND ${CMAKE_COMMAND} -E create_symlink
                $<TARGET_FILE_NAME:fp_height_sdk>
                ${SDK_OUTPUT_DIR}/lib/libfp_height_sdk.so.1
    
    # 复制头文件
    COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_SOURCE_DIR}/include/simple_api.h ${SDK_OUTPUT_DIR}/include/
    COMMAND ${CMAKE_COMMAND} -E copy_directory ${OpenCV_INCLUDE_DIRS}/opencv2 ${SDK_OUTPUT_DIR}/include/opencv2
    
    # 复制OpenCV和ONNX Runtime库
    COMMAND ${CMAKE_COMMAND} -E copy_directory ${OpenCV_LIB_DIR} ${SDK_OUTPUT_DIR}/lib
    
    # 复制模型文件
    COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_SOURCE_DIR}/models ${SDK_OUTPUT_DIR}/models
    
    # 复制示例程序
    COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_SOURCE_DIR}/example/main.cc ${SDK_OUTPUT_DIR}/example/
    COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_SOURCE_DIR}/example/run.sh ${SDK_OUTPUT_DIR}/example/
    
    # 复制README
    COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_SOURCE_DIR}/README.md ${SDK_OUTPUT_DIR}/
    
    DEPENDS fp_height_sdk
    COMMENT "Packaging SDK to ${SDK_OUTPUT_DIR}"
)

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "SDK will be output to: ${SDK_OUTPUT_DIR}")
