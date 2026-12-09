# 简介

通过TensorRT C++ API部署ResNet50模型，输入为本地图片。推理能力编译成两个动态库对外提供：`libllmdeploy_core.so`（并发组件）和 `libllmdeploy_deploy.so`（模型部署），仓库内的主程序和单测都只链接这两个库。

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
│   ├── main.cpp                   # 程序入口: ModelDeploy 的 Init -> LoadModel -> Inference, 单张图片推理并输出类别
│   ├── common/                    # 跨模块公共定义 (header-only)
│   │   ├── CommonDefine.h         # 输入尺寸/通道数常量 + ImageNet-1k 1000 类标签表 (英文, ILSVRC2012 标准类序, constexpr string_view)
│   │   ├── CudaCheck.h            # LLMDEPLOY_CUDA_CHECK 宏: CUDA 调用失败抛 runtime_error
│   │   ├── Logger.h               # TensorRT ILogger 实现: WARNING 及以上输出, 进程级互斥锁保证多线程/多实例日志不交错
│   │   └── NvtxRange.h            # NVTX range RAII 封装: Nsight profiling 打标
│   ├── core/                      # 并发组件 -> libllmdeploy_core.so; 头文件只有声明, 函数实现在 .cpp (两个 Submit 模板的胶水除外)
│   │   ├── CMakeLists.txt         # 共享库 llmdeploy_core
│   │   ├── BoundedQueue.h         # 有界阻塞队列 (流水线的 pipe): Push 返回 false 表示已关闭; Pop 返回 optional, 关闭且读完为 nullopt; Close 幂等, 已入队数据仍可读完
│   │   ├── BoundedQueue.cpp       # 成员函数实现 + BoundedQueue<vector<float>> 的显式实例化
│   │   ├── ThreadPool.h           # 线程池: Submit 返回 std::future, 任务异常经 future.get() 重抛; 析构 join 全部 worker
│   │   ├── ThreadPool.cpp         # 构造、析构、Enqueue (入队并唤醒 worker)、worker 循环
│   │   ├── PipeProducer.h         # 多线程生产端: 线程池执行 make_item, 返回 nullopt 表示跳过; 抛异常则 WaitAll 时重抛; 析构即中止; 队列类型是第二个模板参数, 默认 BoundedQueue<T>
│   │   ├── PipeProducer.cpp       # 成员函数实现 + PipeProducer<vector<float>> 的显式实例化
│   │   ├── PipeConsumer.h         # 单线程消费端: 循环 Pop 交给 handler; handler 抛异常则关闭管道, Join 时原样重抛; 队列类型是第二个模板参数, 默认 BoundedQueue<T>
│   │   ├── PipeConsumer.cpp       # 成员函数实现 + PipeConsumer<vector<float>> 的显式实例化
│   │   ├── InferPipeline.h        # InferPipeline 类: SetPipe/SetProducer/SetConsumer -> Start -> Submit -> WaitStop
│   │   └── InferPipeline.cpp      # 成员函数实现 + InferPipeline<string, vector<float>> 的显式实例化
│   └── deploy/                    # 模型部署 -> libllmdeploy_deploy.so (依赖 core)
│       ├── CMakeLists.txt         # 共享库 llmdeploy_deploy
│       ├── ModelDeploy.h          # 对外唯一入口 (PIMPL): DeploySettings、PipelineOptions、ModelDeploy 类
│       ├── ModelDeploy.cpp        # ModelDeploy 实现: 按 framework 选后端、Init 校验、RunBatchInference 装配
│       ├── ModelDeployImpBase.h   # 后端接口: Init / LoadModel / Inference
│       ├── ModelDeployImpBase.cpp
│       ├── ModelDeployImpTensorRT.h
│       ├── ModelDeployImpTensorRT.cpp  # TensorRT 后端: onnx 解析、engine 构建缓存与推理 (推理前校验当前 GPU 与 Init 指定的一致)
│       ├── ModelDeployImpHelper.h
│       └── ModelDeployImpHelper.cpp   # 图片预处理 (OpenCV): resize -> BGR2RGB -> CHW -> ImageNet 归一化
├── test/                          # gtest 单元测试, 全部用例编进一个可执行文件 LLMDeployTests
│   ├── CMakeLists.txt             # 测试构建: 一个可执行目标 + ctest 注册
│   ├── main.cpp                   # 测试入口: InitGoogleTest + RUN_ALL_TESTS
│   ├── core_template_definitions.h # 单测专用: 定义 LLMDEPLOY_CORE_NO_EXPORTED_INSTANTIATION 并包含 core 的 4 个 .cpp, 让用例能实例化 int 等库里没有的类型
│   ├── test_bounded_queue.cpp     # BoundedQueue: FIFO、满/空阻塞、Close 后排空与解阻塞、多生产者多消费者不丢
│   ├── test_thread_pool.cpp       # ThreadPool: Submit/future/异常传递、并发 Submit 压力
│   ├── test_PipeProducer.cpp      # PipeProducer: 入队与跳过、WaitAll 重抛首个异常、析构中止语义、管道已关闭时跳过任务、自定义队列类型
│   ├── test_PipeConsumer.cpp      # PipeConsumer: 消费到流结束、handler 异常关闭管道并由 Join 重抛、析构兜底、自定义队列类型
│   ├── test_InferPipeline.cpp     # InferPipeline 类: 调用顺序约束、生产端/消费端/两端同时出错、析构中止、自定义队列、只移类型
│   ├── test_ModelDeploy.cpp       # ModelDeploy (mock 后端, 不需要 GPU): Init 语义、调用顺序、RunBatchInference 装配与出错传播
│   ├── test_ModelDeployImpHelper.cpp # ModelDeployImpHelper: BGR->RGB/CHW 布局、ImageNet 归一化、坏路径异常
│   ├── test_ModelDeployTensorRT.cpp # TensorRT 后端真机端到端 + Init 设备校验 (需 GPU; 模型路径经 LLMDEPLOY_ONNX_MODEL 传入, 未设置自动跳过; 多卡用例单卡机器自动跳过)
│   ├── test_logger.cpp            # Logger: 级别过滤、严重级别标签、多线程/多实例并发输出完整性
│   └── test_common_define.cpp     # CommonDefine: 标签表整表哈希守卫、长度与关键下标类名
├── .clang-format                  # Google 风格 (2 空格缩进) 格式化配置
├── .gitignore                     # 忽略 build/、*.engine、third_party/
├── CMakeLists.txt                 # 主构建: 两个共享库 + 可执行 ModelDeployTensorRT + 单测开关 LLMDEPLOY_BUILD_TESTS
└── README.md
```

# 对外使用两个动态库

构建产物在 `build/lib/`：

| 库 | 内容 | 依赖 |
|---|---|---|
| `libllmdeploy_core.so` | `BoundedQueue` / `ThreadPool` / `PipeProducer` / `PipeConsumer` / `InferPipeline`，`vector<float>` 类型的实例化 | 只依赖 libstdc++ / libc |
| `libllmdeploy_deploy.so` | `ModelDeploy` 及其 TensorRT 后端、图片预处理 | core、TensorRT (nvinfer、nvonnxparser)、OpenCV (core、imgproc、imgcodecs)；CUDA Runtime 静态链入 |

外部程序只需要 `src` 作为头文件路径，链接时给出两个库。库名以 `ll` 开头，`-l` 写法要三个 l（`-lllmdeploy_core`），用 `-l:` 写全名最不容易写错：

```bash
g++ -std=c++20 -I<path>/src main.cpp \
    -L<path>/build/lib -l:libllmdeploy_deploy.so -l:libllmdeploy_core.so \
    -Wl,-rpath,<path>/build/lib -o app
```

```cpp
#include "deploy/ModelDeploy.h"

deploy::ModelDeploy model;
deploy::DeploySettings settings;             // 默认: GPU + TensorRT + 设备 0
settings.device_id = 1;
model.Init(settings);                        // 只能调一次; 参数不支持时抛 invalid_argument, 之后可以重新 Init
model.LoadModel("model.onnx");
std::vector<float> output = model.Inference(blob);

deploy::PipelineOptions opt;                 // 批量: 图片路径 -> 预处理 -> 推理 -> on_result
opt.workers = 8;
opt.on_result = [](const std::vector<float>& result) { /* 单线程回调 */ };
model.RunBatchInference({"a.jpg", "b.jpg"}, opt);
```

- `ModelDeploy.h` 是公开头，不包含 OpenCV / TensorRT / CUDA 头。用到 `ModelDeployImpHelper.h`（预处理，需要 OpenCV 头）或 `ModelDeployImpTensorRT.h`（扩展后端，需要 TensorRT / CUDA 头）时才需要这些库的头路径。
- `Init` 之前调用 `LoadModel` / `Inference` / `RunBatchInference` 抛 `logic_error`；`Init` 失败后对象仍是未初始化状态。
- 平台目前只实现了 `Platform::kGpu`。`Platform::kCpu` 和未知的 `framework` 在 `Init` 时抛 `invalid_argument`。设备号越界同样在 `Init` 时抛出。
- 新增后端：继承 `ModelDeployImpBase` 实现 `Init` / `LoadModel` / `Inference`，在 `ModelDeploy::Init` 里按 `framework` 分支登记；也可以用 `ModelDeploy(std::unique_ptr<ModelDeployImpBase>)` 直接注入自定义后端。
- core 的类模板：头文件只有声明，成员函数实现在各自的 `.cpp` 里。库里导出的类型（`BoundedQueue` / `PipeProducer` / `PipeConsumer` 的 `vector<float>`、`InferPipeline<std::string, std::vector<float>>`）直接用，头文件末尾的 `extern template` 保证使用方不会再实例化一份。
- 用库里没有的类型（如 `InferPipeline<int, int>`、自定义队列）时，模板定义必须在程序里可见：把 `src/core` 的 4 个模板 `.cpp` 包进一个源文件，并先定义宏 `LLMDEPLOY_CORE_NO_EXPORTED_INSTANTIATION`（跳过库里已导出类型的显式实例化，避免程序里再出现一份）。单测就是这样做的（`test/core_template_definitions.h`）：

```cpp
#define LLMDEPLOY_CORE_NO_EXPORTED_INSTANTIATION 1
#include "core/BoundedQueue.cpp"
#include "core/InferPipeline.cpp"
#include "core/PipeConsumer.cpp"
#include "core/PipeProducer.cpp"
```

  只包含头文件直接链接，链接期会报 `undefined reference to deploy::InferPipeline<int, int>::Start()`；把这几个 `.cpp` 当独立文件编译也不行（里面只有模板，没有你的类型的实例化）。`ThreadPool` 不是模板，仍从 `libllmdeploy_core.so` 链接。
- `PipeProducer::Submit` 和 `ThreadPool::Submit` 的参数是任意可调用对象，属于函数模板，只能留在头文件：`ThreadPool::Submit` 只把任务打包成 `std::packaged_task`，入队和唤醒交给 `.cpp` 里的 `Enqueue`；`PipeProducer::Submit` 的 lambda 只判断输出是否已关闭，再交给 `.cpp` 里的 `PushItem`。

# 推理流水线结构

```text
图片路径 --> PipeProducer (ThreadPool, 默认 8 线程: 解码 + 预处理)
        --> BoundedQueue (pipe, 默认容量 16)
        --> PipeConsumer (单线程: 推理 + on_result)
```

三段由 `InferPipeline<Input, Item>` 一个类接起来并管生命周期。`Input` 是 `Submit` 进去的类型（推理场景是图片路径），`Item` 是在 pipe 里流动的类型（推理场景是预处理后的 `vector<float>`）：

```cpp
deploy::InferPipeline<Input, Item> pipeline;
pipeline.SetPipe(cap);                          // 或 SetPipe(std::make_shared<Queue>(...))
pipeline.SetProducer(workers, [](const Input& in) -> std::optional<Item> {
  return MakeItem(in);                          // nullopt = 跳过这一条; 抛异常 = 整批失败
});
pipeline.SetConsumer([](Item item) { /* 单线程处理; 抛异常 = 整批失败 */ });
pipeline.Start();
for (const auto& in : inputs) {
  pipeline.Submit(in);
}
pipeline.WaitStop();                            // 等两端都结束; 有异常原样重抛
```

- `model.RunBatchInference(paths, opt)` 是现成入口（`ModelDeploy` 的成员，实现里就是上面这套流程）：阻塞到整批处理完，坏帧由生产端打 warn 并跳过，不中断整批。
- 调用顺序：`SetPipe` / `SetProducer` / `SetConsumer` 只能在 `Start()` 之前，三者缺一 `Start()` 抛 `invalid_argument`；`Start()` 只能调一次；`Submit()` 只能在 `Start()` 之后、`WaitStop()` 之前，否则抛 `logic_error`。
- `WaitStop()`：先等生产端、再等消费端，返回或抛异常时两端线程都已结束，之后可以释放 handler 捕获的资源。未 `Start()` 或已结束时再调是空操作。
- 出错：生产端异常优先重抛；此时消费端若也有异常，由 `PipeConsumer` 析构报到 `cerr`。消费端挂掉后剩余生产任务直接跳过，不再解码。
- 析构等于中止：不调 `WaitStop()` 直接析构，不再接收数据，在跑的生产任务跑完但产出丢弃，已在 pipe 里的数据仍会被消费端处理完，没被重抛的异常打到 `cerr`，析构不抛异常。
- 并发要求：`make_item` 会被多个 worker 并发调用，必须线程安全；除 `make_item` 和 handler 外，所有方法由同一线程调用，不要在 handler 里调 `WaitStop()`。
- 换队列类型：`InferPipeline` 的第三个模板参数、`PipeProducer` / `PipeConsumer` 的第二个模板参数是队列类型，默认 `BoundedQueue<T>`。自定义队列按所在一端提供方法即可：生产端要 `Push(T)`、`IsClosed()`、`Close()`，消费端要 `Pop()`（返回 optional，`nullopt` 表示流结束）和 `Close()`；两端的 `Close()` 都要线程安全且幂等，因为持有者线程和组件内部线程都会调它。
- 直接使用底层组件 `PipeProducer` / `PipeConsumer` 时，`InferPipeline` 内部保证的两条顺序要自己保证：pipe 先于两端构造；生产端 `WaitAll()` 之后再消费端 `Join()`。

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

构建产物：`build/lib/libllmdeploy_core.so`、`build/lib/libllmdeploy_deploy.so`、`build/ModelDeployTensorRT`、`build/test/LLMDeployTests`。可执行文件自带 build 目录的 rpath，在哪个目录运行都能找到库。

运行进行推理，正常输出如下：

```bash
Loading model from: model.onnx
Predicted class index: 392; predicted class name: rock beauty, Holocanthus tricolor
```

跑单测（全部用例在一个可执行文件里）：

```bash
cd build
ctest --output-on-failure                                              # 不设模型路径: GPU 用例自动跳过
LLMDEPLOY_ONNX_MODEL=/path/to/model.onnx ctest --output-on-failure     # 带 GPU 端到端用例
./test/LLMDeployTests --gtest_filter='ModelDeployTest.*'               # 单独跑一组
```

一键构建 + 运行全部可执行文件（1 个测试程序、共 93 个用例 + 主程序推理；单卡机器上多卡用例自动跳过）：

```bash
./scripts/run_all.sh                       # 默认模型 build/model.onnx
./scripts/run_all.sh /path/to/model.onnx   # 指定模型路径
```

# 参考

https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/c-api-docs.html



