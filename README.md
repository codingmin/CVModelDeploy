# 简介

通过TensorRT C++ API部署ResNet50模型，输入为本地图片。推理能力编译成动态库 `libllmdeploy_deploy.so` 对外提供：库只负责模型加载和一次前向，输入输出用类型擦除的 `Tensor` 接口表达，不依赖 OpenCV，和具体任务（分类、检测等）无关。图片预处理（`src/preprocess`）和并发组件（`src/core`）都只有头文件（`.hpp`），批量装配放在应用层（`src/main.cpp`）。仓库内的主程序和单测只链接这一个库。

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
│   ├── main.cpp                   # 程序入口 (应用层示例): LoadModel (每次从 onnx 构建 engine) -> InputInfos 取输入尺寸; 单张图片直接推理, 多张图片用 InferPipeline 装配 (解码预处理 -> 推理), 输出类别; InferFloat 是应用层自己的便捷封装 (MakeTensorView -> Inference -> FromTensor<float>)
│   ├── common/                    # 跨模块公共定义 (header-only)
│   │   ├── CommonDefine.h         # 输入尺寸/通道数/warmup 次数常量 + ImageNet-1k 1000 类标签表 (英文, ILSVRC2012 标准类序, constexpr string_view)
│   │   ├── CudaCheck.h            # LLMDEPLOY_CUDA_CHECK 宏: CUDA 调用失败抛 runtime_error
│   │   ├── Logger.h               # TensorRT ILogger 实现: WARNING 及以上输出, 进程级互斥锁保证多线程/多实例日志不交错
│   │   └── NvtxRange.h            # NVTX range RAII 封装: Nsight profiling 打标
│   ├── core/                      # 并发组件, 只有头文件 (.hpp), 没有单独的构建目标: 类声明和实现在同一个文件里, 不产出 .so
│   │   ├── BoundedQueue.hpp       # 有界阻塞队列 (流水线的 pipe): Push 返回 false 表示已关闭; Pop 返回 optional, 关闭且读完为 nullopt; Close 幂等, 已入队数据仍可读完
│   │   ├── ThreadPool.hpp         # 线程池: Submit 只收任务, 不返回值; WaitStop 跑完已排队任务、join 全部 worker, 再重抛最早提交的任务异常 (只抛一次); 之后 Submit 抛 logic_error; 析构同 WaitStop 但不抛
│   │   ├── PipeProducer.hpp       # 多线程生产端: 线程池执行 make_item, 返回 nullopt 表示跳过; 抛异常则 WaitStop 时重抛; 析构即中止; 队列类型是第二个模板参数, 默认 BoundedQueue<T>
│   │   ├── PipeConsumer.hpp       # 单线程消费端 (线程数为 1 的 ThreadPool): 循环 Pop 交给 handler; handler 抛异常则关闭管道, WaitStop 时原样重抛; 队列类型是第二个模板参数, 默认 BoundedQueue<T>
│   │   └── InferPipeline.hpp      # InferPipeline 类: SetPipe/SetProducer/SetConsumer -> Start -> Submit -> WaitStop
│   ├── preprocess/                # 图片预处理, 只有头文件 (.hpp), 没有单独的构建目标; 依赖 OpenCV
│   │   └── ImagePreprocess.hpp    # ImagePreprocess: resize -> BGR2RGB -> CHW -> ImageNet 归一化, 输出 vector<float>
│   └── deploy/                    # 模型部署 -> libllmdeploy_deploy.so (不依赖 OpenCV; 包含 core 和 Tensor 的头文件)
│       ├── CMakeLists.txt         # 共享库 llmdeploy_deploy: 头文件路径 src 和 Threads 由这里传给单测和主程序
│       ├── Tensor.h               # Tensor 接口 (只有头文件): DType、TensorInfo、TensorView、Tensor、MakeTensorView、FromTensor
│       ├── ModelDeploy.h          # 对外唯一入口 (PIMPL): ModelDeploy 类, 不包含 OpenCV / TensorRT / CUDA 头
│       ├── ModelDeploy.cpp        # ModelDeploy 实现: 构造时创建 TensorRT 后端, 4 个方法原样转发
│       ├── ModelDeployImpBase.h   # 后端纯接口: LoadModel / InputInfos / OutputInfos / Inference
│       ├── ModelDeployImpTensorRT.h
│       └── ModelDeployImpTensorRT.cpp  # TensorRT 后端: onnx 解析与构建、按 I/O 张量枚举并分配缓冲、推理 (加载时记住当前 GPU, 推理前校验当前 GPU 与加载时的一致)
├── test/                          # gtest 单元测试, 全部用例编进一个可执行文件 LLMDeployTests
│   ├── CMakeLists.txt             # 测试构建: 一个可执行目标 + ctest 注册
│   ├── main.cpp                   # 测试入口: InitGoogleTest + RUN_ALL_TESTS
│   ├── test_bounded_queue.cpp     # BoundedQueue: FIFO、满/空阻塞、Close 后排空与解阻塞、多生产者多消费者不丢
│   ├── test_thread_pool.cpp       # ThreadPool: WaitStop 跑完已排队任务、重抛最早提交的任务异常且只抛一次、之后 Submit 抛异常、并发 Submit 压力、析构
│   ├── test_PipeProducer.cpp      # PipeProducer: 入队与跳过、WaitStop 重抛首个异常、析构中止语义、管道已关闭时跳过任务、自定义队列类型
│   ├── test_PipeConsumer.cpp      # PipeConsumer: 消费到流结束、handler 异常关闭管道并由 WaitStop 重抛、析构兜底、自定义队列类型
│   ├── test_InferPipeline.cpp     # InferPipeline 类: 调用顺序约束、生产端/消费端/两端同时出错、析构中止、自定义队列、只移类型
│   ├── test_Tensor.cpp            # Tensor: 各 dtype 的字节宽度、shape 描述与元素个数、MakeTensorView 借用调用方缓冲、FromTensor 往返与 dtype 不匹配
│   ├── test_ImagePreprocess.cpp   # ImagePreprocess: BGR->RGB/CHW 布局、ImageNet 归一化、坏路径异常 (不需要 GPU)
│   ├── test_ModelDeploy.cpp       # ModelDeploy 门面 (真实后端, 加载之前的调用, 不需要 GPU): 各方法抛异常
│   ├── test_ModelDeployTensorRT.cpp # TensorRT 后端真机端到端: 单张/串行/流水线批量、LoadModel 与 input_shapes 校验、InputInfos/OutputInfos、Inference 返回的 Tensor 结构、错误输入 (需 GPU; 模型路径经 LLMDEPLOY_ONNX_MODEL 传入, 未设置自动跳过; 每次运行从 onnx 构建 2 次 engine; 多卡用例单卡机器自动跳过)
│   ├── test_logger.cpp            # Logger: 级别过滤、严重级别标签、多线程/多实例并发输出完整性
│   └── test_common_define.cpp     # CommonDefine: 标签表整表哈希守卫、长度与关键下标类名
├── .clang-format                  # Google 风格 (2 空格缩进) 格式化配置
├── .gitignore                     # 忽略 build/、*.engine、third_party/
├── CMakeLists.txt                 # 主构建: 共享库 llmdeploy_deploy (core、preprocess 是 header-only) + 可执行 ModelDeployTensorRT + 单测开关 LLMDEPLOY_BUILD_TESTS
└── README.md
```

# 对外使用

构建产物在 `build/lib/`，core 和 preprocess 不产出库文件：

| 库 / 头文件 | 内容 | 依赖 |
|---|---|---|
| `libllmdeploy_deploy.so` | `ModelDeploy` 及其 TensorRT 后端 | TensorRT (nvinfer、nvonnxparser)；CUDA Runtime 静态链入。不依赖 OpenCV |
| `src/deploy/Tensor.h` | `DType`、`TensorInfo`、`TensorView`、`Tensor`、`MakeTensorView`、`FromTensor`，只有头文件 | 只依赖 libstdc++ / libc |
| `src/preprocess/ImagePreprocess.hpp` | 图片预处理 | OpenCV (core、imgproc、imgcodecs) |
| `src/core/*.hpp` | `BoundedQueue` / `ThreadPool` / `PipeProducer` / `PipeConsumer` / `InferPipeline`，只有头文件 | 只依赖 libstdc++ / libc，编译时加 `-pthread` |

外部程序只需要 `src` 作为头文件路径；用到 `ModelDeploy` 时再链接这一个库。库名以 `ll` 开头，`-l` 写法要三个 l（`-lllmdeploy_deploy`），用 `-l:` 写全名最不容易写错：

```bash
g++ -std=c++20 -I<path>/src main.cpp \
    -L<path>/build/lib -l:libllmdeploy_deploy.so -pthread \
    -Wl,-rpath,<path>/build/lib -o app
```

不需要图片预处理、流水线或 GPU 相关头文件，只包含 `deploy/ModelDeploy.h` 即可：

```cpp
#include "deploy/ModelDeploy.h"

deploy::ModelDeploy model;                          // 构造即可用, 没有配置项, 后端固定 TensorRT
model.LoadModel("model.onnx", {{1, 3, 224, 224}});  // 输入是动态维度的 onnx 必须给 input_shapes

std::vector<deploy::TensorInfo> inputs = model.InputInfos();    // 每个输入的 name / dtype / shape
std::vector<deploy::TensorInfo> outputs = model.OutputInfos();  // 每个输出的 name / dtype / shape
std::vector<float> blob = /* 应用层按 inputs[0].shape 准备好的数据 */;
std::vector<deploy::Tensor> result = model.Inference({deploy::MakeTensorView(blob, inputs[0].shape)});
std::vector<float> logits = deploy::FromTensor<float>(result[0]);
```

- 调用顺序：构造 → `LoadModel` → `InputInfos` / `OutputInfos` / `Inference`。加载成功之前这三个方法都抛 `runtime_error`（engine 还没建好）；`LoadModel` 失败（如路径不存在）后对象还能再次加载。
- `LoadModel` 只生效一次：成功之后再调用直接返回，不会换模型。
- `LoadModel(model_path, input_shapes = {})`：`input_shapes` 按 onnx 输入顺序给出每个输入的固定 shape。onnx 的输入维度全是固定值时可以不传；有动态维度（如本仓库 ResNet50 的 `pixel_values [-1,-1,-1,-1]`）必须传，否则抛 `runtime_error` 并提示 `needs input_shapes`。维度个数要和 onnx 一致、每个维度 >= 1、onnx 里已经固定的维度不能改，否则抛异常。库只建一个 kMIN = kOPT = kMAX 的优化 profile，不支持动态 batch。
- 用的 GPU 是调用 `LoadModel` 时该线程的当前设备（多卡时先 `cudaSetDevice` 再加载，或用 `CUDA_VISIBLE_DEVICES`）。`Inference` 时线程的当前设备与加载时不一致抛 `runtime_error`。多卡路径没有在多卡机器上验证。
- `Inference` 不是线程安全的：同一个 `ModelDeploy` 同一时刻只能有一个线程调用。放在流水线里时由单线程的消费端调用。
- 新增后端：继承 `ModelDeployImpBase` 实现全部四个方法；要让 `ModelDeploy` 用新后端，改 `ModelDeploy::ModelDeploy()` 里创建的后端类型。自定义后端不经过 `ModelDeploy`，直接使用。
- `ModelDeployImpBase.h`、`ModelDeployImpTensorRT.h` 是库内部头，后者需要 TensorRT / CUDA 头路径。

# Tensor 接口

`src/deploy/Tensor.h` 用类型擦除描述一块数据，库不关心它是图片、文本还是别的。`DType` 目前覆盖 f32 / f16 / i8 / i32 / i64 / bool；后端遇到不支持的 dtype（如 fp8）在加载时抛异常。

| 类型 | 用途 | 内存归属 |
|---|---|---|
| `TensorInfo` | `name` + `dtype` + `shape`，`InputInfos()` / `OutputInfos()` 的返回值 | - |
| `TensorView` | `dtype` + `shape` + `const void* data`，`Inference` 的输入 | 借用调用方的内存，不拷贝 |
| `Tensor` | `dtype` + `shape` + `std::vector<std::byte> data`，`Inference` 的输出 | 拥有数据 |

```cpp
std::vector<float> blob = ...;                                          // 按 InputInfos()[0].shape 准备
deploy::TensorView view = deploy::MakeTensorView(blob, inputs[0].shape); // 元素个数与 shape 不符抛 invalid_argument
std::vector<deploy::Tensor> outputs = model.Inference({view});          // 顺序、个数与 InputInfos() 一致
std::vector<float> logits = deploy::FromTensor<float>(outputs[0]);       // dtype 不是 f32 抛 runtime_error
```

- `MakeTensorView(values, shape)` 只接受 `float` / `int8_t` / `int32_t` / `int64_t` 的 `std::vector`；其他类型（含 bool）直接填 `TensorView` 的三个字段。
- `Inference` 入参检查：个数、dtype、shape 与 `InputInfos()` 不一致，或 `data` 为空，都抛 `runtime_error`，消息带张量名和期望值/实际值。
- `Inference` 只有这一个形式，没有 `vector<float>` 的便捷重载。单输入单输出的分类模型，`MakeTensorView` → `Inference` → `FromTensor<float>` 这三步每个应用都要写，可以在应用层包成一个函数（`src/main.cpp` 和单测里的 `InferFloat`）。库不提供这个封装：它对多输入、多输出或非 f32 的模型不成立，而 `ModelDeploy` 只放任何后端、任何模型都能实现的函数。
- 元素个数与 shape 不符在 `MakeTensorView` 这一步抛 `invalid_argument`，不进入库。
- 输出数据在库的 pinned 缓冲里，`Tensor` 是它的一份拷贝。

# engine 构建

`LoadModel` 每次调用都从 onnx 构建 engine（ResNet50 本机约 20 秒），engine 只在内存里，进程结束即丢弃，不写任何文件。库里暂不提供 engine 缓存，也没有加载 / 保存 engine 的接口：这类接口是 TensorRT 专属的形状（显卡 + TensorRT 版本），等上线需要缩短启动时间或接入第二个后端时再按实际需求加。

# 推理流水线结构

```text
图片路径 --> PipeProducer (ThreadPool, 默认 8 线程: 解码 + 预处理)
        --> BoundedQueue (pipe, 默认容量 16)
        --> PipeConsumer (单线程: 推理 + 输出)
```

三段由 `InferPipeline<Input, Item>` 一个类接起来并管生命周期。`Input` 是 `Submit` 进去的类型（推理场景是图片路径），`Item` 是在 pipe 里流动的类型（`src/main.cpp` 里是带路径的预处理结果）：

```cpp
struct Frame {
  std::string path;
  std::vector<float> blob;
};

deploy::InferPipeline<std::string, Frame> pipeline;
pipeline.SetPipe(cap);                          // 或 SetPipe(std::make_shared<Queue>(...))
pipeline.SetProducer(workers, [target_h, target_w](const std::string& path)
                                     -> std::optional<Frame> {
  try {
    return Frame{path, deploy::ImagePreprocess::PreprocessImage(path, target_h, target_w)};
  } catch (const std::exception&) {
    std::cout << "warn: decode failed, skip frame: " << path << std::endl;
    return std::nullopt;                        // nullopt = 跳过这一条
  }
});
const std::vector<int64_t> input_shape = input.shape;              // input 取自 InputInfos()
pipeline.SetConsumer([&model, &results, input_shape](Frame frame) {
  results.push_back(Top1Index(InferFloat(model, frame.blob, input_shape)));
});
pipeline.Start();
for (const std::string& path : image_paths) {
  pipeline.Submit(path);
}
pipeline.WaitStop();                            // 等两端都结束; 有异常原样重抛
```

- 库里没有批量入口：`ModelDeploy` 只有一次 `Inference`，批量 = 应用层用 `InferPipeline` 把"预处理 → 推理 → 结果处理"装配起来。`src/main.cpp` 的 `RunBatch` 就是上面这段，`target_h` / `target_w` 和 `input` 取自 `InputInfos()`；`InferFloat` 是 `main.cpp` 里的应用层函数（`MakeTensorView` → `Inference` → `FromTensor<float>`）。解码失败的帧由生产端打 warn 并跳过，不中断整批。
- `make_item` 返回 nullopt 或抛异常：nullopt 表示跳过这一条；抛异常表示整批失败。
- 调用顺序：`SetPipe` / `SetProducer` / `SetConsumer` 只能在 `Start()` 之前，三者缺一 `Start()` 抛 `invalid_argument`；`Start()` 只能调一次；`Submit()` 只能在 `Start()` 之后、`WaitStop()` 之前，否则抛 `logic_error`。
- `WaitStop()`：先等生产端（`PipeProducer::WaitStop`）、再等消费端（`PipeConsumer::WaitStop`），返回或抛异常时两端线程都已结束，之后可以释放 handler 捕获的资源。未 `Start()` 或已结束时再调是空操作。
- 出错：生产端异常优先重抛；此时消费端若也有异常，由 `PipeConsumer` 析构报到 `cerr`。消费端挂掉后剩余生产任务直接跳过，不再解码。
- 析构等于中止：不调 `WaitStop()` 直接析构，不再接收数据，在跑的生产任务跑完但产出丢弃，已在 pipe 里的数据仍会被消费端处理完，没被重抛的异常打到 `cerr`，析构不抛异常。
- 并发要求：`make_item` 会被多个 worker 并发调用，必须线程安全；除 `make_item` 和 handler 外，所有方法由同一线程调用，不要在 handler 里调 `WaitStop()`。
- 推理在消费端的线程里执行。单卡机器上没有问题；多卡且模型加载在非 0 号卡时，新线程的当前设备是 0，`Inference` 会因设备不一致抛异常（未在多卡机器上验证）。
- 换队列类型：`InferPipeline` 的第三个模板参数、`PipeProducer` / `PipeConsumer` 的第二个模板参数是队列类型，默认 `BoundedQueue<T>`。自定义队列按所在一端提供方法即可：生产端要 `Push(T)`、`IsClosed()`、`Close()`，消费端要 `Pop()`（返回 optional，`nullopt` 表示流结束）和 `Close()`；两端的 `Close()` 都要线程安全且幂等，因为持有者线程和组件内部线程都会调它。
- 直接使用底层组件 `PipeProducer` / `PipeConsumer` 时，`InferPipeline` 内部保证的两条顺序要自己保证：pipe 先于两端构造；生产端 `WaitStop()` 之后再消费端 `WaitStop()`。
- `PipeProducer::Submit` 和 `ThreadPool::Submit` 的参数是任意可调用对象，属于函数模板，不返回值（没有 future）；`InferPipeline::Submit` 传给它的 lambda 按移动捕获持有 `Input`，所以 `Input` 可以是只移动类型。
- 三个组件的等待函数都叫 `WaitStop()`，都不返回值，任务成败由异常表达。`ThreadPool::WaitStop()`：不再接收任务，跑完所有已排队的任务，join 全部 worker，然后重抛任务异常（保留原始类型；多个任务失败时抛最早提交的那个；只抛一次，再调不抛）；之后 `Submit` 抛 `logic_error`。析构做同样的事但不抛，任务异常被丢弃。
- `PipeProducer::WaitStop()`：先等线程池，再关闭输出 pipe；有任务出错也是先关闭 pipe 再重抛。`PipeConsumer::WaitStop()`：先关闭输入 pipe（读完已入队的数据后 `Pop` 返回 nullopt），再等循环线程结束；handler 抛异常时管道已被关闭，异常原样重抛，只抛一次。

# 快速运行

1、环境及相关依赖

- Ubuntu 22.04.5 LTS

- Cuda Driver 580.178.04
- CUDA Toolkit 12.8
- TensorRT 10.16.1.11-1
- OpenCV 4.5.4
- GTest 1.14 (libgtest-dev; 单测开关 LLMDEPLOY_BUILD_TESTS=ON 时必需)
- CMake 3.28 及以上（`CMakeLists.txt` 第 1 行的最低版本；CUDA 由 `find_package(CUDAToolkit)` 查找）

2、下载代码

```git
git clone https://github.com/codingmin/LLMDeploy.git
```

3、huggingface上下载模型

```git
git clone https://huggingface.co/onnx-community/resnet-50-ONNX
```

4、进入代码目录之后，编译和运行（模型 onnx 路径作为第一个命令行参数，后面跟任意张图片）

```bash
mkdir build 
cd build
cmake ..
make -j8
./ModelDeployTensorRT /path/to/model.onnx /path/to/image.jpg                 # 单张: 直接推理
./ModelDeployTensorRT /path/to/model.onnx a.jpg b.jpg c.jpg                  # 多张: InferPipeline 批量
./ModelDeployTensorRT /path/to/model.onnx                                    # 不给图片, 默认当前目录的 fishOne.jpg
```

查看帮助：

```bash
./ModelDeployTensorRT -h
```

构建产物：`build/lib/libllmdeploy_deploy.so`、`build/ModelDeployTensorRT`、`build/test/LLMDeployTests`。可执行文件自带 build 目录的 rpath，在哪个目录运行都能找到库。

每次运行都会先从 onnx 构建 engine（ResNet50 约 20 秒，这期间只有 `Building engine from ONNX ...` 一行），然后打印输入输出信息和 warmup 耗时。正常输出如下：

```bash
Model: /path/to/model.onnx
Building engine from ONNX ...
[ModelDeployImpTensorRT] LoadModel: /path/to/model.onnx: input "pixel_values" f32 [1,3,224,224]
[ModelDeployImpTensorRT] LoadModel: /path/to/model.onnx: output "logits" f32 [1,1000]
[ModelDeployImpTensorRT] warmup: 3 runs in 5.97171 ms
fishOne.jpg -> predicted class index: 392; predicted class name: rock beauty, Holocanthus tricolor
```

多张图片时每张输出一行类别，最后一行是批量耗时；读不了的图片 OpenCV 先打一条 `imread_` 告警，程序再打 warn 并跳过（下面的例子传了 4 个路径，其中 1 个不存在）：

```bash
[ WARN:0@16.283] global ./modules/imgcodecs/src/loadsave.cpp (239) findDecoder imread_('/nonexistent/x.jpg'): can't open/read file: check file path/integrity
warn: decode failed, skip frame: /nonexistent/x.jpg
fishOne.jpg -> predicted class index: 392; predicted class name: rock beauty, Holocanthus tricolor
fishOne.jpg -> predicted class index: 392; predicted class name: rock beauty, Holocanthus tricolor
fishOne.jpg -> predicted class index: 392; predicted class name: rock beauty, Holocanthus tricolor
[Batch] 3/4 images in 13.4817 ms (222.524 img/s)
```

跑单测（全部用例在一个可执行文件里，共 106 个）：

```bash
cd build
ctest --output-on-failure                                              # 不设模型路径: GPU 用例自动跳过, 92 通过 + 14 跳过
LLMDEPLOY_ONNX_MODEL=/path/to/model.onnx ctest --output-on-failure     # 带 GPU 端到端用例: 105 通过 + 1 跳过, 约 32 秒
./test/LLMDeployTests --gtest_filter='TensorTest.*'                    # 单独跑一组
```

带模型时跳过的用例是 `ModelDeployTensorRTTest.InferenceOnOtherGpuThrows`（需要多卡）。带模型每次运行会从 onnx 构建 2 次 engine（共享实例一次，加载失败后恢复的用例一次），不写任何文件。

一键构建 + 运行全部可执行文件（1 个测试程序、共 106 个用例 + 主程序推理；单卡机器上多卡用例自动跳过）：

```bash
./scripts/run_all.sh                       # 默认模型 build/model.onnx
./scripts/run_all.sh /path/to/model.onnx   # 指定模型路径
```

# 参考

https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/c-api-docs.html



