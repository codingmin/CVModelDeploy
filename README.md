# 简介

通过TensorRT C++ API部署ResNet50分类和YOLOv8检测模型，输入为本地图片，每个任务一个示例程序（`ResNet50Classify`、`YoloV8Detect`），是两个独立的可执行目标。推理能力编译成动态库 `libllmdeploy_deploy.so` 对外提供：库只负责模型加载和一次前向，输入输出用类型擦除的 `Tensor` 接口表达，不依赖 OpenCV，和具体任务（分类、检测等）无关。图片预处理（`src/preprocess` → `libllmdeploy_preprocess.so`）和结果后处理（`src/postprocess` → `libllmdeploy_postprocess.so`）各是一个动态库，声明在 `.h`、实现在 `.cpp`，里面都是静态函数，同样只提供基本能力，怎么串联由调用方决定。并发组件（`src/core`）是只有头文件的模板。两个程序共用的应用层代码（命令行解析、流水线装配、存图规则）在 `src/app/AppCommon`，每个任务自己的预处理、后处理和装配写在各自的 main 文件里。

# 目录结构与文件用途

```text
LLMDeploy/
├── assets/
│   ├── fishOne.jpg                # 分类测试图片 (构建时自动拷贝到 build 目录)
│   └── bus.jpg                    # 检测测试图片: Ultralytics 仓库的 bus.jpg, 宽 810 高 1080 (构建时也拷贝到 build 目录)
├── docs/
│   ├── CPP_STYLE_GUIDE.md         # C++ 编码规范
│   └── PERFORMANCE_HISTORY.md     # 性能优化过程记录
├── scripts/
│   └── run_all.sh                 # 一键构建 + 运行: ctest 全部单测 + 分类程序推理 (模型路径可选参数, 默认 build/model.onnx)
├── src/                           # 代码零注释, 组件说明见本树与 docs/
│   ├── app/                       # 应用层 (示例程序): 两个可执行目标 ResNet50Classify / YoloV8Detect + 内部静态库 app_common
│   │   ├── CMakeLists.txt         # app_common (STATIC) + ResNet50Classify + YoloV8Detect; 可执行文件输出到 build 根目录
│   │   ├── AppCommon.h            # 两个程序共用的应用层接口: CommandLine / ParseArguments / RequireImageInput / InferFloat / LoadImage / SaveAnnotated / RunBatch / PrintBatch
│   │   ├── AppCommon.cpp          # AppCommon 实现: 命令行解析与数值校验、输入输出形状检查、InferFloat (MakeTensorView -> Inference -> FromTensor<float>)、读图、存图 (不覆盖已有文件)、批量统计
│   │   ├── ClassifyMain.cpp       # 分类程序入口 (ResNet50 / ImageNet): LoadModel (每次从 onnx 构建 engine) -> InputInfos 取输入尺寸; 单张图片直接推理, 多张图片用 RunBatch (InferPipeline) 装配; ImagePreprocess 预处理 -> 推理 -> 取最大分量 -> 打印类别, 带 --save-dir 时把类别名画到图上
│   │   └── DetectMain.cpp         # 检测程序入口 (YOLOv8 / COCO): LoadModel -> InputInfos / OutputInfos 取输入尺寸和类别数; 单张直接推理, 多张用 RunBatch; Letterbox 预处理 -> 推理 -> YoloDetect::Decode -> 打印检测框, 带 --save-dir 时画框存图
│   ├── common/                    # 跨模块公共定义 (header-only)
│   │   ├── CommonDefine.h         # 通道数 (kChannelNum)、warmup 次数 (kWarmupRuns) 常量
│   │   ├── ImagenetLabels.h       # ImageNet-1k 1000 类标签表 (英文, ILSVRC2012 标准类序, constexpr string_view), 分类输出用
│   │   ├── CocoLabels.h           # COCO 80 类标签表 (标准类序, constexpr string_view), 检测输出为 80 类时使用
│   │   ├── LetterboxInfo.h        # LetterboxInfo: letterbox 的缩放比例 (gain) 和补边 (left / top); 预处理写入、后处理读取; 放在 common 是为了预处理和后处理的头文件互不依赖
│   │   ├── CudaCheck.h            # LLMDEPLOY_CUDA_CHECK 宏: CUDA 调用失败抛 runtime_error
│   │   ├── Logger.h               # TensorRT ILogger 实现: WARNING 及以上输出, 进程级互斥锁保证多线程/多实例日志不交错
│   │   └── NvtxRange.h            # NVTX range RAII 封装: Nsight profiling 打标
│   ├── core/                      # 并发组件, 只有头文件 (.hpp), 没有单独的构建目标: 类声明和实现在同一个文件里, 不产出 .so
│   │   ├── BoundedQueue.hpp       # 有界阻塞队列 (流水线的 pipe): Push 返回 false 表示已关闭; Pop 返回 optional, 关闭且读完为 nullopt; Close 幂等, 已入队数据仍可读完
│   │   ├── ThreadPool.hpp         # 线程池: Submit 只收任务, 不返回值; WaitStop 跑完已排队任务、join 全部 worker, 再重抛最早提交的任务异常 (只抛一次); 之后 Submit 抛 logic_error; 析构同 WaitStop 但不抛
│   │   ├── PipeProducer.hpp       # 多线程生产端: 线程池执行 make_item, 返回 nullopt 表示跳过; 抛异常则 WaitStop 时重抛; 析构即中止; 队列类型是第二个模板参数, 默认 BoundedQueue<T>
│   │   ├── PipeConsumer.hpp       # 单线程消费端 (线程数为 1 的 ThreadPool): 循环 Pop 交给 handler; handler 抛异常则关闭管道, WaitStop 时原样重抛; 队列类型是第二个模板参数, 默认 BoundedQueue<T>
│   │   └── InferPipeline.hpp      # InferPipeline 类: SetPipe/SetProducer/SetConsumer -> Start -> Submit -> WaitStop
│   ├── preprocess/                # 图片预处理 -> libllmdeploy_preprocess.so; 声明在 .h, 实现在 .cpp (不是模板); 依赖 OpenCV
│   │   ├── CMakeLists.txt         # 共享库 llmdeploy_preprocess
│   │   ├── ImagePreprocess.h      # ImagePreprocess 类声明 (静态函数)
│   │   ├── ImagePreprocess.cpp    # ImagePreprocess: resize -> BGR2RGB -> CHW -> ImageNet 归一化, 输出 vector<float> (分类)
│   │   ├── Letterbox.h            # Letterbox 类声明 (静态函数)
│   │   └── Letterbox.cpp          # Letterbox: 等比缩放 + 上下或左右补 114 到正方形 (与 Ultralytics 逐像素一致), 再转 RGB CHW 并除以 255, 输出 vector<float> (检测); 缩放比例和补边写进调用方传入的 LetterboxInfo, 后处理把框还原到原图要用
│   ├── postprocess/               # 结果后处理 -> libllmdeploy_postprocess.so; 声明在 .h, 实现在 .cpp (不是模板); 依赖 OpenCV
│   │   ├── CMakeLists.txt         # 共享库 llmdeploy_postprocess
│   │   ├── YoloDetect.h           # YoloDetect 类声明 (静态函数) 和 Detection
│   │   ├── YoloDetect.cpp         # YoloDetect: Decode 把 YOLOv8 检测头的输出 [1, 4 + classes, anchors] 解成 Detection 列表 (原图像素坐标 xyxy + 分数 + 类别下标), 阈值过滤和 NMS 规则与 Ultralytics 一致
│   │   ├── Visualize.h            # Visualize 类声明 (静态函数)
│   │   └── Visualize.cpp          # Visualize: 画检测框和标签 (DrawDetections / DrawLabel), 类别配色 (ClassColor), 标签文本 (FormatLabel)
│   └── deploy/                    # 模型部署 -> libllmdeploy_deploy.so (不依赖 OpenCV; 包含 core 和 Tensor 的头文件)
│       ├── CMakeLists.txt         # 共享库 llmdeploy_deploy: 头文件路径 src 和 Threads 由这里传给单测和应用层
│       ├── Tensor.h               # Tensor 接口 (只有头文件): DType、TensorInfo、TensorView、Tensor、MakeTensorView、FromTensor
│       ├── ModelDeploy.h          # 对外唯一入口 (PIMPL): ModelDeploy 类, 不包含 OpenCV / TensorRT / CUDA 头
│       ├── ModelDeploy.cpp        # ModelDeploy 实现: 构造时创建 TensorRT 后端, 4 个方法原样转发
│       ├── ModelDeployImpBase.h   # 后端纯接口: LoadModel / InputInfos / OutputInfos / Inference
│       ├── ModelDeployImpTensorRT.h
│       └── ModelDeployImpTensorRT.cpp  # TensorRT 后端: onnx 解析与构建、按 I/O 张量枚举并分配缓冲、推理 (加载时记住当前 GPU, 推理前校验当前 GPU 与加载时的一致)
├── test/                          # gtest 单元测试, 全部用例编进一个可执行文件 LLMDeployTests; 文件名 = test_ + 被测文件名 (标签表用表名)
│   ├── CMakeLists.txt             # 测试构建: 一个可执行目标 + ctest 注册
│   ├── main.cpp                   # 测试入口: InitGoogleTest + RUN_ALL_TESTS
│   ├── test_AppCommon.cpp         # AppCommon: 命令行解析 (选项取值、缺值、未知选项、重复选项、数值校验)、读图、存图不覆盖已有文件、RunBatch 的跳过与异常重抛 (不需要 GPU)
│   ├── test_BoundedQueue.cpp      # BoundedQueue: FIFO、满/空阻塞、Close 后排空与解阻塞、多生产者多消费者不丢
│   ├── test_ThreadPool.cpp        # ThreadPool: WaitStop 跑完已排队任务、重抛最早提交的任务异常且只抛一次、之后 Submit 抛异常、并发 Submit 压力、析构
│   ├── test_PipeProducer.cpp      # PipeProducer: 入队与跳过、WaitStop 重抛首个异常、析构中止语义、管道已关闭时跳过任务、自定义队列类型
│   ├── test_PipeConsumer.cpp      # PipeConsumer: 消费到流结束、handler 异常关闭管道并由 WaitStop 重抛、析构兜底、自定义队列类型
│   ├── test_InferPipeline.cpp     # InferPipeline 类: 调用顺序约束、生产端/消费端/两端同时出错、析构中止、自定义队列、只移类型
│   ├── test_Tensor.cpp            # Tensor: 各 dtype 的字节宽度、shape 描述与元素个数、MakeTensorView 借用调用方缓冲、FromTensor 往返与 dtype 不匹配
│   ├── test_ImagePreprocess.cpp   # ImagePreprocess: BGR->RGB/CHW 布局、ImageNet 归一化、坏路径异常 (不需要 GPU)
│   ├── test_Letterbox.cpp         # Letterbox: 等比缩放与补边位置、奇数像素归哪一侧、放大/缩小、缩放尺寸取整 (四舍六入五取偶)、线性插值、ToBlob 的 RGB/CHW/255、非连续 Mat、空图和坏参数异常 (不需要 GPU)
│   ├── test_Visualize.cpp         # Visualize: 配色循环、标签文本、标签不出图、超宽文本缩小、白色文字、小数坐标取整、越界框裁剪、空图异常 (不需要 GPU)
│   ├── test_YoloDetect.cpp        # YoloDetect: 取最大类别、置信度和 IoU 的边界、同类/跨类抑制、排序、max_det、max_nms 上限、letterbox 还原与裁剪、参数校验 (不需要 GPU); 真机端到端用例对照 Ultralytics 的参考框 (需 GPU, 模型路径经 LLMDEPLOY_YOLO_ONNX 传入, 未设置自动跳过)
│   ├── test_ModelDeploy.cpp       # ModelDeploy 门面 (真实后端, 加载之前的调用, 不需要 GPU): 各方法抛异常
│   ├── test_ModelDeployImpTensorRT.cpp # TensorRT 后端真机端到端: 单张/串行/流水线批量、LoadModel 与 input_shapes 校验、InputInfos/OutputInfos、Inference 返回的 Tensor 结构、错误输入 (需 GPU; 模型路径经 LLMDEPLOY_ONNX_MODEL 传入, 未设置自动跳过; 每次运行从 onnx 构建 2 次 engine; 多卡用例单卡机器自动跳过)
│   ├── test_Logger.cpp            # Logger: 级别过滤、严重级别标签、多线程/多实例并发输出完整性
│   ├── test_ImagenetLabels.cpp    # ImageNet 标签表: 整表哈希守卫、长度与关键下标类名
│   └── test_CocoLabels.cpp        # COCO 标签表: 长度、整表哈希守卫、首尾类名
├── .clang-format                  # Google 风格 (2 空格缩进) 格式化配置
├── .gitignore                     # 忽略 build/、*.engine、third_party/
├── CMakeLists.txt                 # 主构建: 三个共享库 (llmdeploy_deploy、llmdeploy_preprocess、llmdeploy_postprocess; core 是 header-only) + 两个示例程序 + 单测开关 LLMDEPLOY_BUILD_TESTS
└── README.md
```

# 对外使用

构建产物在 `build/lib/`，共三个共享库。`src/core` 不产出库文件；`build/src/app/libapp_common.a` 是两个示例程序内部的静态库，不对外：

| 库 / 头文件 | 内容 | 依赖 |
|---|---|---|
| `libllmdeploy_deploy.so` | `ModelDeploy` 及其 TensorRT 后端 | TensorRT (nvinfer、nvonnxparser)；CUDA Runtime 静态链入。不依赖 OpenCV |
| `src/deploy/Tensor.h` | `DType`、`TensorInfo`、`TensorView`、`Tensor`、`MakeTensorView`、`FromTensor`，只有头文件 | 只依赖 libstdc++ / libc |
| `libllmdeploy_preprocess.so`（`src/preprocess/ImagePreprocess.h`） | 分类图片预处理 | OpenCV (core、imgproc、imgcodecs) |
| `libllmdeploy_preprocess.so`（`src/preprocess/Letterbox.h`） | 检测图片预处理 (letterbox) | OpenCV (core、imgproc) |
| `libllmdeploy_postprocess.so`（`src/postprocess/YoloDetect.h`） | YOLOv8 检测输出解码 + NMS | 头文件只包含 OpenCV 的 `core.hpp` 和 `src/common/LetterboxInfo.h`，不包含预处理库的头文件；编译时要带 OpenCV 头文件；库本身不依赖另外两个库 |
| `libllmdeploy_postprocess.so`（`src/postprocess/Visualize.h`） | 画检测框和标签 | OpenCV (core、imgproc) |
| `src/common/LetterboxInfo.h` | `LetterboxInfo`：letterbox 的缩放比例 `gain` 和补边 `left` / `top`，预处理写入、调用方传给后处理 | 只依赖 libstdc++ / libc |
| `src/common/CocoLabels.h`、`src/common/ImagenetLabels.h` | COCO 80 类、ImageNet-1k 1000 类标签表 | 只依赖 libstdc++ / libc |
| `src/core/*.hpp` | `BoundedQueue` / `ThreadPool` / `PipeProducer` / `PipeConsumer` / `InferPipeline`，只有头文件 | 只依赖 libstdc++ / libc，编译时加 `-pthread` |

外部程序只需要 `src` 作为头文件路径，用到哪个组件就链接哪个库。预处理和后处理两个库的头文件互不包含，共用的只有 `src/common/LetterboxInfo.h`：`Letterbox::Resize` 把缩放比例和补边写进去，调用方再传给 `YoloDetect::Decode`，所以只做后处理时不需要包含预处理库的头文件。库名以 `ll` 开头，`-l` 写法要三个 l（`-lllmdeploy_deploy`），用 `-l:` 写全名最不容易写错。只用 `ModelDeploy` 时不需要图片预处理、流水线或 GPU 相关头文件，只包含 `deploy/ModelDeploy.h`：

```bash
g++ -std=c++20 -I<path>/src main.cpp \
    -L<path>/build/lib -l:libllmdeploy_deploy.so -pthread \
    -Wl,-rpath,<path>/build/lib -o app
```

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

用到图片预处理或后处理时再链接对应的库，并带上 OpenCV 头文件和自己调用到的 OpenCV 库。OpenCV 头文件用 `-isystem`：GCC 13 下用 `-I` 会在本机 OpenCV 的头文件里报一批 `-Wdeprecated-enum-enum-conversion` 警告。

```bash
g++ -std=c++20 -I<path>/src -isystem /usr/include/opencv4 main.cpp \
    -L<path>/build/lib -l:libllmdeploy_preprocess.so -l:libllmdeploy_postprocess.so \
    -lopencv_imgcodecs -lopencv_imgproc -lopencv_core \
    -Wl,-rpath,<path>/build/lib -o app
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
- `Inference` 只有这一个形式，没有 `vector<float>` 的便捷重载。单输入单输出的分类模型，`MakeTensorView` → `Inference` → `FromTensor<float>` 这三步每个应用都要写，可以在应用层包成一个函数（`src/app/AppCommon.cpp` 里的 `InferFloat`，两个示例程序共用；单测里有同名的测试辅助函数）。库不提供这个封装：它对多输入、多输出或非 f32 的模型不成立，而 `ModelDeploy` 只放任何后端、任何模型都能实现的函数。
- 元素个数与 shape 不符在 `MakeTensorView` 这一步抛 `invalid_argument`，不进入库。
- 输出数据在库的 pinned 缓冲里，`Tensor` 是它的一份拷贝。

# engine 构建

`LoadModel` 每次调用都从 onnx 构建 engine（ResNet50 本机约 20 秒，YOLOv8n 约 48 秒），engine 只在内存里，进程结束即丢弃，不写任何文件。库里暂不提供 engine 缓存，也没有加载 / 保存 engine 的接口：这类接口是 TensorRT 专属的形状（显卡 + TensorRT 版本），等上线需要缩短启动时间或接入第二个后端时再按实际需求加。

ResNet50 的 onnx 输入是动态维度，`LoadModel` 要传 `input_shapes`，所以分类程序用 `--imgsz` 决定输入边长（默认 224）。YOLOv8 的 onnx 输入是固定尺寸（官方导出默认 640），onnx 里固定的维度不能改：`--imgsz` 和 onnx 不一致时 `LoadModel` 在构建 engine 之前就抛异常，例如

```text
error: ModelDeployImpTensorRT::LoadModel: dim 2 of input images is fixed to 640 by the onnx file, got 224
```

# 推理流水线结构

```text
图片路径 --> PipeProducer (ThreadPool, 默认 8 线程: 解码 + 预处理)
        --> BoundedQueue (pipe, 默认容量 16)
        --> PipeConsumer (单线程: 推理 + 输出)
```

三段由 `InferPipeline<Input, Item>` 一个类接起来并管生命周期。`Input` 是 `Submit` 进去的类型（推理场景是图片路径），`Item` 是在 pipe 里流动的类型。两个示例程序的 `Item` 都是带路径的预处理结果 `Frame`，各自按任务定义：分类是 `path` + `blob` + `image`，检测多两个 letterbox 参数（`image` 只在带 `--save-dir` 时保留，存图要用）：

```cpp
struct Frame {                  // 分类程序的定义; 检测程序多 letterbox 和 original_size 两个字段
  std::string path;
  std::vector<float> blob;
  cv::Mat image;
};

deploy::InferPipeline<std::string, Frame> pipeline;
pipeline.SetPipe(cap);                          // 或 SetPipe(std::make_shared<Queue>(...))
pipeline.SetProducer(workers, [&context](const std::string& path) -> std::optional<Frame> {
  try {
    return LoadFrame(path, context);            // imread + 按任务做预处理
  } catch (const std::exception&) {
    std::cout << "warn: decode failed, skip frame: " << path << std::endl;
    return std::nullopt;                        // nullopt = 跳过这一条
  }
});
pipeline.SetConsumer([&context, &results](Frame frame) {
  results.push_back(RunFrame(context, frame));  // 推理 + 后处理 ( + 存图 ); context 里有 model 和取自 InputInfos() 的 input_shape
});
pipeline.Start();
for (const std::string& path : image_paths) {
  pipeline.Submit(path);
}
pipeline.WaitStop();                            // 等两端都结束; 有异常原样重抛
```

`src/app/AppCommon.h` 的 `RunBatch<Item>(paths, load, run)` 就是上面这段的函数模板形式（生产线程数、队列容量是 `app::kWorkers`、`app::kQueueCap`）：`load(path)` 返回 `Item`，抛异常则打 warn 并跳过这一帧；`run(item)` 在消费端线程里执行；返回提交数、完成数和耗时。两个示例程序只需要给出自己的 `LoadFrame` 和 `RunFrame`：

```cpp
const app::BatchStats stats = app::RunBatch<Frame>(
    image_paths, [&context](const std::string& path) { return LoadFrame(path, context); },
    [&](Frame frame) { results.push_back(RunFrame(context, frame)); });
```

- 库里没有批量入口：`ModelDeploy` 只有一次 `Inference`，批量 = 应用层用 `InferPipeline` 把"预处理 → 推理 → 结果处理"装配起来。应用层把这段装配写成函数模板 `app::RunBatch<Item>(paths, load, run)`，两个示例程序传进各自的 `LoadFrame` / `RunFrame`；输入边长来自 `--imgsz`，`input_shape` 取自 `InputInfos()`。解码失败的帧由生产端打 warn 并跳过，不中断整批。
- 结果行在批量结束后由主线程统一打印。带 `--save-dir` 时消费端推理完一帧立刻画框存图，原图随 `Frame` 释放，不会整批积压在内存里；存图耗时计入批量耗时，`saved:` 和 `warn: already exists` 两类提示跟随该帧的结果行一起打印。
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

# 检测预处理与后处理

YOLOv8 检测用到的预处理和后处理是 `libllmdeploy_preprocess` / `libllmdeploy_postprocess` 里的静态函数（声明在 `.h`，实现在 `.cpp`），和 `ModelDeploy` 一样只提供最基本的能力，怎么串联由调用方决定。三个函数的规则与 Ultralytics 8.4 导出 onnx 时的约定一致，官方 onnx 不需要改预处理和后处理：

```cpp
#include "postprocess/YoloDetect.h"
#include "preprocess/Letterbox.h"

deploy::LetterboxInfo letterbox;
const cv::Mat padded = deploy::Letterbox::Resize(image, 640, letterbox);  // 等比缩放 + 补边
const std::vector<float> blob = deploy::Letterbox::ToBlob(padded);        // RGB、CHW、/255
std::vector<float> output = /* blob 送进 Inference 后 FromTensor<float> 的结果 */;
const std::vector<deploy::Detection> detections = deploy::YoloDetect::Decode(
    output, 80, 8400, letterbox, image.size(), 0.25f, 0.7f, 300);
deploy::Visualize::DrawDetections(canvas, detections, labels);            // labels 见下方
```

`Detection` 是原图像素坐标的 `x1` / `y1` / `x2` / `y2`、分数 `score`、类别下标 `class_index`（从 0 开始），按分数从高到低排列。`labels` 是 `std::vector<std::string_view>`，80 类的模型可以直接用 `common/CocoLabels.h` 里的 `coco_labels`（`std::array<std::string_view, 80>`）。

- `Letterbox::Resize(image, target, info)`：比例 r = min(target / 高, target / 宽)，缩放后的宽高取整（四舍六入五取偶，和 Python 的 `round` 一致）；左侧和上侧补 `round((target - new) / 2 - 0.1)`，其余补在右侧和下侧，所以多出的那 1 个像素落在右边或下边；补边值 114，插值 INTER_LINEAR。`info.gain` = r，`info.left` / `info.top` = 左侧和上侧的补边宽度，后处理还原坐标要用。`LetterboxInfo` 定义在 `common/LetterboxInfo.h`，预处理和后处理都只包含这一个头文件。空图或 `target < 1` 抛 `runtime_error`。
- `Letterbox::ToBlob(image)`：BGR → RGB，HWC → CHW，除以 255，输出 `vector<float>`；要求非空的 3 通道图，否则抛 `runtime_error`。
- `YoloDetect::Decode(output, num_classes, num_anchors, letterbox, original_size, conf, iou, max_det)`：`output` 是 `[1, 4 + num_classes, num_anchors]` 按行展开的一维数组，前 4 行是 letterbox 图上的 cx / cy / w / h，之后每行是一个类别的分数（YOLOv8 没有单独的 objectness）。
  - 每个 anchor 只取分数最大的类别，分数 `> conf` 才成为候选（等于不算）。
  - 候选按分数从高到低（分数相同按 anchor 顺序），同类之间贪心 NMS：与某个已保留框的 IoU `> iou` 的被抑制（等于不抑制），不同类别互不影响；最多保留 `max_det` 个；候选超过 30000 个时只处理分数最高的 30000 个。
  - 坐标还原：`(x - left) / gain`，再裁剪到原图范围内。
  - 类别数或 anchor 数 < 1、`output` 的大小和参数对不上、阈值不在 [0, 1]、`max_det < 1`，都抛 `invalid_argument`。
- `Visualize::DrawDetections(image, detections, labels)`：每个类别一种颜色（6 色循环，`ClassColor`），线宽为图片短边 / 400（至少 1 像素）；标签（`FormatLabel`：`类别名 分数`，没有类别名时 `class 下标 分数`）写在框的上方，框贴着图片顶部时写在框内。越出图片的框裁剪后再画，完全在图外的不画。`DrawLabel` 保证标签整体落在图内。两个函数遇到空图抛 `runtime_error`。

和 Ultralytics 的一致性（用 Ultralytics 8.4.48 + onnxruntime，对同一个 onnx 跑 16 张图：横图、竖图、奇数尺寸、近方形、极小、1920x1080、超宽、灰度、带 alpha 通道等）：

- 送进模型的输入张量和 Ultralytics 逐位相同（16 张图最大差值都是 0），即 `Letterbox::Resize` + `ToBlob` 与 Ultralytics 的 LetterBox 预处理逐像素一致。
- 检测结果的数量和类别顺序 16 张图全部一致；分数差不超过 1.8e-3，框坐标差不超过 0.28 像素，这部分来自 TensorRT 与 onnxruntime 的数值差异。
- 把 Ultralytics 的原始输出交给 `YoloDetect::Decode`，得到的框和分数与 Ultralytics 自己的结果差不超过 1.3e-6，即后处理规则等价。
- 单测 `YoloDetectGpuTest.EndToEndDetectsTheBusImageWithTensorRT` 把 bus.jpg 的 5 个参考框（同样来自 Ultralytics）固化为回归断言，坐标容差 3 像素、分数容差 0.03。

限制：

- 只支持检测模型（YOLOv8 detect 导出的 onnx）。seg / pose / obb 的输出是 `[1, 4 + 类别数 + 额外行数, anchor 数]`，形状上和检测区分不了，结果不保证正确。
- 两个示例程序只处理单输入、单输出、f32、NCHW 3 通道的模型；fp16 导出的 onnx 会被拒绝并提示 `export the model without half precision`。
- 官方 `yolov8n.onnx` 及其权重来自 Ultralytics，遵循 AGPL-3.0（Ultralytics 提供商业授权），商用前自行评估。

# 快速运行

1、环境及相关依赖

- Ubuntu 24.04.5 LTS
- Cuda Driver 615.71.09
- CUDA Toolkit 13.2
- TensorRT 10.16.1.11-1+cuda13.2
- OpenCV 4.6.0
- GTest 1.14 (libgtest-dev; 单测开关 LLMDEPLOY_BUILD_TESTS=ON 时必需)
- CMake 3.28 及以上（`CMakeLists.txt` 第 1 行的最低版本；CUDA 由 `find_package(CUDAToolkit)` 查找）

2、下载代码

```git
git clone https://github.com/codingmin/LLMDeploy.git
```

3、下载模型

ResNet50（ImageNet-1k 分类，huggingface）：

```git
git clone https://huggingface.co/onnx-community/resnet-50-ONNX
```

YOLOv8n（COCO 80 类检测，Ultralytics 官方导出的 onnx：输入 `images` f32 [1,3,640,640]，输出 `output0` f32 [1,84,8400]）：

```bash
wget -O yolov8n.onnx https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.onnx
```

文件大小 12,851,049 字节，sha256 `b2bc52f40e8e1c532427d5bde3575a5d5b571b739fab2c6df443733ed1589cbd`。

4、进入代码目录之后，编译和运行（模型 onnx 路径作为第一个命令行参数，后面跟任意张图片）

```bash
mkdir build
cd build
cmake ..
make -j8
./ResNet50Classify /path/to/model.onnx /path/to/image.jpg                     # 单张: 直接推理
./ResNet50Classify /path/to/model.onnx a.jpg b.jpg c.jpg                      # 多张: InferPipeline 批量
./ResNet50Classify /path/to/model.onnx                                        # 不给图片, 默认当前目录的 fishOne.jpg
./YoloV8Detect /path/to/yolov8n.onnx ../assets/bus.jpg --save-dir runs/yolo   # YOLOv8 检测, 画框后的图存到 runs/yolo
./YoloV8Detect /path/to/yolov8n.onnx                                          # 不给图片, 默认当前目录的 bus.jpg
```

分类用 `ResNet50Classify`，检测用 `YoloV8Detect`，程序不按模型形状自动切换。两个程序都要求模型是单输入、单输出、f32、NCHW 3 通道；输出形状和程序对不上时报 `error: unsupported output ...`，退出码 1，例如拿 ResNet50 的 onnx 跑检测程序：

```text
error: unsupported output [1,1000]: expected [1, 4 + classes, anchors] for YOLOv8 detection
```

分类要求输出元素个数是 1000（ImageNet，类名取自 `ImagenetLabels.h`），检测要求输出是 `[1, 4 + 类别数, anchor 数]`（类别数是 80 时用 COCO 标签名，否则显示 `class N`）。拿 YOLOv8 的 onnx 跑分类程序时，默认的 `--imgsz 224` 先和 onnx 里固定的 640 对不上，`LoadModel` 直接报错（见"engine 构建"一节）。

查看帮助（`-h` / `--help` 在参数的任意位置都生效）：

```bash
./ResNet50Classify -h
./YoloV8Detect -h
```

两个程序共用的选项：

| 选项 | 含义 | 默认值 |
|---|---|---|
| `--imgsz N` | 模型输入边长。ResNet50 的 onnx 是动态输入，可以改；YOLOv8 的 onnx 是固定输入，必须和导出尺寸一致，否则 `LoadModel` 在构建 engine 之前就报错 | 分类 224，检测 640 |
| `--save-dir DIR` | 把画了结果的图存到 DIR（目录不存在会创建）；DIR 里已有同名文件时不覆盖，只打一条 warn。分类存带类别名的图（标签在左上角，距上边和左边 3% 图高），检测存带框和标签的图 | 不存图 |
| `-h`, `--help` | 打印帮助并退出 | - |

只有 `YoloV8Detect` 有的选项（`ResNet50Classify` 不认识，报 `unknown option: --conf`）：

| 选项 | 含义 | 默认值 |
|---|---|---|
| `--conf F` | 检测置信度阈值，分数大于 F 的框保留 | 0.25 |
| `--iou F` | 检测 NMS 的 IoU 阈值 | 0.7 |

不认识的选项、缺值的选项、不在 [0, 1] 的 `--conf` / `--iou`、小于 1 的 `--imgsz`、`--save-dir` 指向一个已有文件，都在构建 engine 之前报 `error: ...`，退出码 1。

选项分两层：`--imgsz`、`--save-dir` 由 `app::ParseArguments` 处理；只属于某个程序的选项由该程序登记一张选项表（`app::Option{name, apply}`），`YoloV8Detect` 登记 `--conf`、`--iou`，`ResNet50Classify` 给空表。解析时先判断选项认不认识，再判断有没有值，所以 `ResNet50Classify` 遇到 `--conf` 时，后面跟不跟值都报 `unknown option: --conf`；认识的选项缺值才报 `option X needs a value`。

构建产物：`build/lib/` 下的三个共享库（`libllmdeploy_deploy.so`、`libllmdeploy_preprocess.so`、`libllmdeploy_postprocess.so`）、`build/ResNet50Classify`、`build/YoloV8Detect`、`build/test/LLMDeployTests`。可执行文件自带 build 目录的 rpath，在哪个目录运行都能找到库。

每次运行都会先从 onnx 构建 engine（ResNet50 约 20 秒，YOLOv8n 约 48 秒，这期间只有 `Building engine from ONNX ...` 一行），然后打印输入输出信息和 warmup 耗时。分类的正常输出如下：

```bash
Model: /path/to/model.onnx
Building engine from ONNX ...
[ModelDeployImpTensorRT] LoadModel: /path/to/model.onnx: input "pixel_values" f32 [1,3,224,224]
[ModelDeployImpTensorRT] LoadModel: /path/to/model.onnx: output "logits" f32 [1,1000]
[ModelDeployImpTensorRT] warmup: 3 runs in 5.97171 ms
fishOne.jpg -> predicted class index: 392; predicted class name: rock beauty, Holocanthus tricolor
```

检测每张图片先打一行目标个数，再每个目标一行（类别、分数、原图坐标 x1 y1 x2 y2，四舍五入到整数像素），带 `--save-dir` 时最后是存图提示：

```bash
../assets/bus.jpg -> 5 objects
  person 0.89 [670, 381, 810, 880]
  person 0.88 [222, 407, 344, 856]
  person 0.88 [51, 397, 244, 905]
  bus 0.84 [31, 231, 801, 776]
  person 0.44 [0, 550, 58, 868]
saved: runs/yolo/bus.jpg
```

多张图片时每张图片输出自己的结果行，最后一行是批量耗时；读不了的图片 OpenCV 先打一条 `imread_` 告警，程序再打 warn 并跳过（下面的例子传了 4 个路径，其中 1 个不存在）：

```bash
[ WARN:0@16.283] global ./modules/imgcodecs/src/loadsave.cpp (239) findDecoder imread_('/nonexistent/x.jpg'): can't open/read file: check file path/integrity
warn: decode failed, skip frame: /nonexistent/x.jpg
fishOne.jpg -> predicted class index: 392; predicted class name: rock beauty, Holocanthus tricolor
fishOne.jpg -> predicted class index: 392; predicted class name: rock beauty, Holocanthus tricolor
fishOne.jpg -> predicted class index: 392; predicted class name: rock beauty, Holocanthus tricolor
[Batch] 3/4 images in 13.4817 ms (222.524 img/s)
```

跑单测（全部用例在一个可执行文件里，共 181 个；两个模型路径都通过环境变量传入，没传的 GPU 用例自动跳过）：

```bash
cd build
ctest --output-on-failure                                              # 不设模型路径: 166 通过 + 15 跳过, 约 1 秒
LLMDEPLOY_ONNX_MODEL=/path/to/model.onnx ctest --output-on-failure     # 只给 ResNet50: 179 通过 + 2 跳过, 约 30 秒
LLMDEPLOY_ONNX_MODEL=/path/to/model.onnx LLMDEPLOY_YOLO_ONNX=/path/to/yolov8n.onnx \
  ctest --output-on-failure                                            # 两个都给: 180 通过 + 1 跳过, 约 80 秒
./test/LLMDeployTests --gtest_filter='LetterboxTest.*:YoloDetectTest.*'  # 单独跑几组 (过滤表达式用冒号分隔, 不要加空格)
```

耗时主要是构建 engine，GPU 同时被其他程序占用时会明显变长。两个模型都给时跳过的用例是 `ModelDeployImpTensorRTTest.InferenceOnOtherGpuThrows`（需要多卡）。每次运行构建 engine 的次数：ResNet50 2 次（共享实例一次，加载失败后恢复的用例一次），YOLOv8n 1 次，不写任何文件。单测通过编译期宏 `TEST_ASSET` / `YOLO_TEST_ASSET` 引用 `assets/` 下的两张图片，不依赖 build 目录里的拷贝。

一键构建 + 运行全部可执行文件（1 个测试程序、共 181 个用例 + 分类程序推理；单卡机器上多卡用例自动跳过）：

```bash
./scripts/run_all.sh                       # 默认模型 build/model.onnx
./scripts/run_all.sh /path/to/model.onnx   # 指定模型路径
```

`run_all.sh` 只给 ctest 传 ResNet50 的模型路径，只运行分类程序 `ResNet50Classify`；检测程序 `YoloV8Detect` 需要单独运行。要同时跑 YOLO 的 GPU 用例，在环境里设 `LLMDEPLOY_YOLO_ONNX` 即可（ctest 会继承环境变量）。

# 参考

https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/c-api-docs.html



