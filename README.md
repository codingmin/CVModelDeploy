# 简介

通过TensorRT C++ API部署ResNet50模型，输入为本地图片。

# 目录结构与文件用途

```text
LLMDeploy/
├── assets/
│   └── fishOne.jpg                # 推理测试图片 (构建时自动拷贝到 build 目录)
├── docs/
│   ├── CPP_STYLE_GUIDE.md         # C++ 编码规范
│   └── PERFORMANCE_HISTORY.md     # 性能优化过程记录
├── scripts/
│   └── run_all.sh                 # 一键构建 + 运行: ctest 全部单测 + 主程序推理 (模型路径可选参数, 默认 build/model.onnx)
├── src/                           # 代码零注释, 组件说明见本树与 docs/
│   ├── main.cpp                   # 程序入口: 加载模型 -> 单张图片推理并输出类别
│   ├── common/                    # 跨模块公共定义
│   │   ├── CommonDefine.h         # 输入尺寸/通道数常量 + ImageNet-1k 1000 类标签表 (英文, ILSVRC2012 标准类序, constexpr string_view)
│   │   ├── CudaCheck.h            # LLMDEPLOY_CUDA_CHECK 宏: CUDA 调用失败抛 runtime_error
│   │   ├── Logger.h               # TensorRT ILogger 实现: WARNING 及以上输出, 进程级互斥锁保证多线程/多实例日志不交错
│   │   └── NvtxRange.h            # NVTX range RAII 封装: Nsight profiling 打标
│   ├── core/                      # 通用并发基础组件 (header-only)
│   │   ├── BoundedQueue.hpp       # 有界阻塞队列: 多生产者-多消费者同步原语
│   │   ├── InferPipeline.hpp      # 推理流水线: PipelineOptions + RunBatchInference 装配; 坏帧由生产端记 warn 日志且不入队, 空帧哨兵结束消费
│   │   └── ThreadPool.hpp         # 线程池: Submit 返回 std::future, 任务异常经 future.get() 重抛; 析构 join 全部 worker
│   └── deploy/                    # TensorRT 模型部署核心
│       ├── IModelDeploy.h         # 模型部署抽象接口 (LoadModel/Inference)
│       ├── ModelDeployTensorRT.*  # 接口的 TensorRT 实现: onnx 解析、engine 构建缓存与推理 (推理前校验当前 GPU 与加载时一致)
│       └── ModelDeployHelper.*    # 工具函数: 图片预处理、top-1 索引计算
├── test/                          # gtest 单元测试 (ctest 可跑)
│   ├── CMakeLists.txt             # 测试构建: llmdeploy_add_test 统一注册
│   ├── test_bounded_queue.cpp     # BoundedQueue: 生产者消费者、满/空阻塞、析构语义
│   ├── test_thread_pool.cpp       # ThreadPool: Submit/future/异常传递、并发 Submit 压力
│   ├── test_infer_pipeline.cpp    # InferPipeline: CPU 侧流水线逻辑
│   ├── test_ModelDeployHelper.cpp # ModelDeployHelper: BGR->RGB/CHW 布局、ImageNet 归一化、坏路径异常
│   ├── test_ModelDeployTensorRT.cpp # 真机端到端推理 + GPU 校验 (需 GPU; 模型路径经 LLMDEPLOY_ONNX_MODEL 传入, 未设置自动跳过; 多卡用例单卡机器自动跳过)
│   ├── test_logger.cpp            # Logger: 级别过滤、严重级别标签、多线程/多实例并发输出完整性
│   └── test_common_define.cpp     # CommonDefine: 标签表整表哈希守卫、长度与关键下标类名
├── .clang-format                  # Google 风格 (2 空格缩进) 格式化配置
├── .gitignore                     # 忽略 build/、*.engine、third_party/
├── CMakeLists.txt                 # 主构建: 可执行 ModelDeployTensorRT + 单测开关 LLMDEPLOY_BUILD_TESTS
└── README.md
```

# 快速运行

1、环境及相关依赖

- Ubuntu 22.04.5 LTS

- Cuda Driver 580.178.04
- CUDA Toolkit 12.8
- TensorRT 10.16.1.11-1
- OpenCV 4.5.4
- GTest 1.14 (libgtest-dev; 单测开关 LLMDEPLOY_BUILD_TESTS=ON 时必需)
- CMake 3.22.1

2、下载代码

```git
git clone https://github.com/codingmin/LLMDeploy.git
```

3、huggingface上下载模型

```git
git clone https://huggingface.co/onnx-community/resnet-50-ONNX
```

4、进入代码目录之后，编译和运行（模型 onnx 路径作为命令行参数传入）

```bash
mkdir build 
cd build
cmake ..
make -j8
./ModelDeployTensorRT /path/to/model.onnx [/path/to/image.jpg]

查看帮助：

```bash
./ModelDeployTensorRT -h
```
```

运行进行推理，正常输出如下：

```bash
Loading model from: model.onnx
Predicted class index: 392; predicted class name: rock beauty, Holocanthus tricolor
```

一键构建 + 运行全部可执行文件（7 个 gtest 单测、共 37 个用例 + 主程序推理）：

```bash
./scripts/run_all.sh                       # 默认模型 build/model.onnx
./scripts/run_all.sh /path/to/model.onnx   # 指定模型路径
```

# 参考

https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/c-api-docs.html



