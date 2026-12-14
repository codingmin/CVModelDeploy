# 简介

通过TensorRT C++ API部署ResNet50分类和YOLOv8检测模型，输入为本地图片，每个任务一个示例程序（`ResNet50Classify`、`YoloV8Detect`），是两个独立的可执行目标。
- 推理能力编译成动态库 `libllmdeploy_deploy.so` 对外提供：库只负责模型加载和一次前向，输入输出用类型擦除的 `Tensor` 接口表达，不依赖 OpenCV，和具体任务（分类、检测等）无关。
- 图片预处理（`src/preprocess` → `libllmdeploy_preprocess.so`）和结果后处理（`src/postprocess` → `libllmdeploy_postprocess.so`）各是一个动态库，同样只提供基本能力，怎么串联由调用方决定。
- 模型库（`src/model` → `libllmdeploy_model.so`）把"一个模型怎么用"统一成接口 `IModel`：`PrepareFrame` 接收内存像素视图与来源标识（`ImageInput`）并完成该模型的预处理，不耦合文件路径；`RunFrame` 对一帧做推理和后处理并返回结果；`ResNet50`、`YoloV8` 两个类实现这个接口，构造时加载模型。
- 并发组件（`src/core`）是只有头文件的模板。
- 两个程序共用的应用层代码（命令行解析、读图组装 `ImageInput`、用 `InferPipeline` 把 `PrepareFrame` / `RunFrame` 串成批量、结果打印）在 `src/app/AppCommon`，每个任务的 main 文件只负责构造对应的模型类并调用。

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
│   │   ├── AppCommon.h            # 两个程序共用的应用层接口: CommandLine / ParseArguments / RunSingle / RunBatch / Report / PrintBatch / RunModel; 不含 OpenCV
│   │   ├── AppCommon.cpp          # AppCommon 实现: 命令行解析与数值校验、读图组装 ImageInput、RunSingle / RunBatch (用 InferPipeline 装配 IModel 的 PrepareFrame / RunFrame)、结果行与批量统计打印
│   │   ├── ClassifyMain.cpp       # 分类程序入口 (ResNet50 / ImageNet): 解析命令行 -> 构造 deploy::ResNet50 (构造时从 onnx 构建 engine) -> app::RunModel (单张直接推理, 多张批量)
│   │   └── DetectMain.cpp         # 检测程序入口 (YOLOv8 / COCO): 解析命令行 (--conf / --iou) -> 构造 deploy::YoloV8 -> app::RunModel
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
│   ├── model/                     # 模型库 -> libllmdeploy_model.so: 统一接口 IModel, 每个模型一个类; 依赖 deploy / preprocess / postprocess 三个库
│   │   ├── CMakeLists.txt         # 共享库 llmdeploy_model
│   │   ├── IModel.h               # PixelFormat / ImageView / ImageInput、纯接口基类 FrameBase / ResultBase、IModel 抽象类 (PrepareFrame / RunFrame); 只依赖标准库
│   │   ├── IModel.cpp             # FrameBase / ResultBase / IModel 三个析构函数的定义 (vtable 和 RTTI 留在库里)
│   │   ├── ModelHelper.h          # 库内部函数声明: RequireImageInput / RequireClassOutputShape / RequireDetectionOutputShape / InferFloat / ToCvMatBgr / ValidateSaveDir / SaveAnnotated (不对外)
│   │   ├── ModelHelper.cpp        # 输入输出形状校验、一次前向 (MakeTensorView -> Inference -> FromTensor<float>)、ImageView 转 BGR Mat (零拷贝/深拷贝、RGB2BGR、padded step)、存图 (默认 .jpg、不覆盖已有文件)
│   │   ├── ResNet50.h             # ResNet50Config / ResNet50Frame / ResNet50Result / ResNet50 类声明
│   │   ├── ResNet50.cpp           # ResNet50: 构造时校验参数并加载模型, 输出必须是 [1, 1000]; PrepareFrame = ImageView 转 BGR + ImagePreprocess 预处理, RunFrame = 推理 -> 取最大分量 -> 类名
│   │   ├── YoloV8.h               # YoloV8Config / YoloV8Frame / YoloV8Result / YoloV8 类声明
│   │   └── YoloV8.cpp             # YoloV8: 构造时校验参数并加载模型, 输出必须是 [1, 4 + 类别数, anchor 数]; PrepareFrame = ImageView 转 BGR + Letterbox 预处理, RunFrame = 推理 -> YoloDetect::Decode
│   └── deploy/                    # 模型部署 -> libllmdeploy_deploy.so (不依赖 OpenCV; 包含 core 和 Tensor 的头文件)
│       ├── CMakeLists.txt         # 共享库 llmdeploy_deploy: 头文件路径 src 和 Threads 由这里传给单测和应用层
│       ├── Tensor.h               # Tensor 接口 (只有头文件): DType、TensorInfo、TensorView、Tensor、MakeTensorView、FromTensor
│       ├── ModelDeploy.h          # 对外唯一入口 (PIMPL): ModelDeploy 类, 不包含 OpenCV / TensorRT / CUDA 头
│       ├── ModelDeploy.cpp        # ModelDeploy 实现: 构造时创建 TensorRT 后端, 4 个方法原样转发
│       ├── ModelDeployImpBase.h   # 后端纯接口: LoadModel / InputInfos / OutputInfos / Inference
│       ├── ModelDeployImpTensorRT.h
│       └── ModelDeployImpTensorRT.cpp  # TensorRT 后端: onnx 解析与构建、按 I/O 张量枚举并分配缓冲、推理 (加载时记住当前 GPU, 推理前校验当前 GPU 与加载时的一致)
├── test/                          # gtest 单元测试, 全部用例编进一个可执行文件 LLMDeployTests; 子目录与 src/ 一一对应, 文件名 = test_ + 被测文件名 (标签表用表名)
│   ├── CMakeLists.txt             # 测试构建: 一个可执行目标 + ctest 注册
│   ├── main.cpp                   # 测试入口: InitGoogleTest + RUN_ALL_TESTS
│   ├── app/
│   │   └── test_AppCommon.cpp     # AppCommon: 命令行解析 (选项取值、缺值、未知选项、重复选项、数值校验)、RunSingle / RunBatch / RunModel (真实测试图 + 假 IModel: 读图组装 ImageInput、缺失图报错/跳过、PrepareFrame 与消费端异常重抛、空指针报错、参数校验、输出分发), 不需要 GPU
│   ├── common/
│   │   ├── test_CocoLabels.cpp    # COCO 标签表: 长度、整表哈希守卫、首尾类名
│   │   ├── test_ImagenetLabels.cpp # ImageNet 标签表: 整表哈希守卫、长度与关键下标类名
│   │   └── test_Logger.cpp        # Logger: 级别过滤、严重级别标签、多线程/多实例并发输出完整性
│   ├── core/
│   │   ├── test_BoundedQueue.cpp  # BoundedQueue: FIFO、满/空阻塞、Close 后排空与解阻塞、多生产者多消费者不丢
│   │   ├── test_InferPipeline.cpp # InferPipeline 类: 调用顺序约束、生产端/消费端/两端同时出错、析构中止、自定义队列、只移类型
│   │   ├── test_PipeConsumer.cpp  # PipeConsumer: 消费到流结束、handler 异常关闭管道并由 WaitStop 重抛、析构兜底、自定义队列类型
│   │   ├── test_PipeProducer.cpp  # PipeProducer: 入队与跳过、WaitStop 重抛首个异常、析构中止语义、管道已关闭时跳过任务、自定义队列类型
│   │   └── test_ThreadPool.cpp    # ThreadPool: WaitStop 跑完已排队任务、重抛最早提交的任务异常且只抛一次、之后 Submit 抛异常、并发 Submit 压力、析构
│   ├── deploy/
│   │   ├── test_ModelDeploy.cpp   # ModelDeploy 门面 (真实后端, 加载之前的调用, 不需要 GPU): 各方法抛异常
│   │   ├── test_ModelDeployImpTensorRT.cpp # TensorRT 后端真机端到端: 单张/串行/流水线批量、LoadModel 与 input_shapes 校验、InputInfos/OutputInfos、Inference 返回的 Tensor 结构、错误输入 (需 GPU; 模型路径经 LLMDEPLOY_ONNX_MODEL 传入, 未设置自动跳过; 每次运行从 onnx 构建 2 次 engine; 多卡用例单卡机器自动跳过)
│   │   └── test_Tensor.cpp        # Tensor: 各 dtype 的字节宽度、shape 描述与元素个数、MakeTensorView 借用调用方缓冲、FromTensor 往返与 dtype 不匹配
│   ├── model/
│   │   ├── test_ModelHelper.cpp   # ModelHelper: ImageView/ImageInput 默认值、ToCvMatBgr (kBGR8 零拷贝与深拷贝、kRGB8 转 BGR、padded step、非法视图校验)、save_dir 校验、存图默认补 .jpg / 不覆盖已有文件 / 拒绝非法 source_id、加载前 RequireImageInput 抛异常、分类/检测输出形状校验 RequireClassOutputShape / RequireDetectionOutputShape (不需要 GPU)
│   │   ├── test_ResNet50.cpp      # ResNet50: 配置默认值、结果文本 (含/不含 source_id、含 note)、构造参数校验、save_dir 指向文件、模型文件不存在 (不需要 GPU); 真机端到端 PrepareFrame / RunFrame (kBGR8 / kRGB8 / padded step / 空 source_id / 非法输入)、错误的帧类型、批量 (需 GPU, 模型路径经 LLMDEPLOY_ONNX_MODEL 传入, 未设置自动跳过)
│   │   └── test_YoloV8.cpp        # YoloV8: 配置默认值、结果文本 (0 / 1 / 多个目标、含/不含 source_id、含 note、坐标取整)、构造参数校验 (img_size / conf / iou / max_det 的临界值和 NaN)、save_dir 指向文件、模型文件不存在 (不需要 GPU); 真机端到端 PrepareFrame / RunFrame (kBGR8 / kRGB8 / padded step / 空 source_id / 非法输入)、错误的帧类型、批量 (需 GPU, 模型路径经 LLMDEPLOY_YOLO_ONNX 传入, 未设置自动跳过)
│   ├── postprocess/
│   │   ├── test_Visualize.cpp     # Visualize: 配色循环、标签文本、标签不出图、超宽文本缩小、白色文字、小数坐标取整、越界框裁剪、空图异常 (不需要 GPU)
│   │   └── test_YoloDetect.cpp    # YoloDetect: 取最大类别、置信度和 IoU 的边界、同类/跨类抑制、排序、max_det、max_nms 上限、letterbox 还原与裁剪、参数校验 (不需要 GPU); 真机端到端用例对照 Ultralytics 的参考框 (需 GPU, 模型路径经 LLMDEPLOY_YOLO_ONNX 传入, 未设置自动跳过)
│   └── preprocess/
│       ├── test_ImagePreprocess.cpp # ImagePreprocess: BGR->RGB/CHW 布局、ImageNet 归一化、坏路径异常 (不需要 GPU)
│       └── test_Letterbox.cpp     # Letterbox: 等比缩放与补边位置、奇数像素归哪一侧、放大/缩小、缩放尺寸取整 (四舍六入五取偶)、线性插值、ToBlob 的 RGB/CHW/255、非连续 Mat、空图和坏参数异常 (不需要 GPU)
├── .clang-format                  # Google 风格 (2 空格缩进) 格式化配置
├── .gitignore                     # 忽略 build/、*.engine、third_party/
├── CMakeLists.txt                 # 主构建: 四个共享库 (llmdeploy_deploy、llmdeploy_preprocess、llmdeploy_postprocess、llmdeploy_model; core 是 header-only) + 两个示例程序 + 单测开关 LLMDEPLOY_BUILD_TESTS
└── README.md
```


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

构建产物：`build/lib/` 下的四个共享库（`libllmdeploy_deploy.so`、`libllmdeploy_preprocess.so`、`libllmdeploy_postprocess.so`、`libllmdeploy_model.so`）、`build/ResNet50Classify`、`build/YoloV8Detect`、`build/test/LLMDeployTests`。可执行文件自带 build 目录的 rpath，在哪个目录运行都能找到库。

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

跑单测（全部用例在一个可执行文件里，共 213 个；两个模型路径都通过环境变量传入，没传的 GPU 用例自动跳过）：

```bash
cd build
ctest --output-on-failure                                              # 不设模型路径: 192 通过 + 21 跳过, 约 2 秒
LLMDEPLOY_ONNX_MODEL=/path/to/model.onnx ctest --output-on-failure     # 只给 ResNet50: 208 通过 + 5 跳过, 约 36 秒
LLMDEPLOY_ONNX_MODEL=/path/to/model.onnx LLMDEPLOY_YOLO_ONNX=/path/to/yolov8n.onnx \
  ctest --output-on-failure                                            # 两个都给: 212 通过 + 1 跳过, 约 113 秒
./test/LLMDeployTests --gtest_filter='LetterboxTest.*:YoloDetectTest.*'  # 单独跑几组 (过滤表达式用冒号分隔, 不要加空格)
```

耗时主要是构建 engine，GPU 同时被其他程序占用时会明显变长。两个模型都给时跳过的用例是 `ModelDeployImpTensorRTTest.InferenceOnOtherGpuThrows`（需要多卡）。每次运行构建 engine 的次数：ResNet50 3 次（`ModelDeployImpTensorRTTest` 共享实例与恢复用例各 1 次、`ResNet50Test` 共享实例 1 次），YOLOv8n 2 次（`YoloDetectGpuTest`、`YoloV8Test` 共享实例各 1 次），不写任何文件。单测通过编译期宏 `TEST_ASSET` / `YOLO_TEST_ASSET` 引用 `assets/` 下的两张图片，不依赖 build 目录里的拷贝。

一键构建 + 运行全部可执行文件（1 个测试程序、共 213 个用例 + 分类程序推理；单卡机器上多卡用例自动跳过）：

```bash
./scripts/run_all.sh                       # 默认模型 build/model.onnx
./scripts/run_all.sh /path/to/model.onnx   # 指定模型路径
```

`run_all.sh` 只给 ctest 传 ResNet50 的模型路径，只运行分类程序 `ResNet50Classify`；检测程序 `YoloV8Detect` 需要单独运行。要同时跑 YOLO 的 GPU 用例，在环境里设 `LLMDEPLOY_YOLO_ONNX` 即可（ctest 会继承环境变量）。

# 结果展示
<img width="810" height="1080" alt="bus" src="https://github.com/user-attachments/assets/2e5eaf5a-1c4c-4863-b9ff-5d62d278625b" />
<img width="1280" height="1280" alt="fishOne" src="https://github.com/user-attachments/assets/0a80f5c3-53d9-4d1c-9681-0da8d7e79b52" />

# 参考

https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/c-api-docs.html



