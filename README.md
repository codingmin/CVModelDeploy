# 简介

通过TensorRT C++ API部署ResNet50分类和YOLOv8检测模型，输入为本地图片，每个任务一个示例程序（`ResNet50Classify`、`YoloV8Detect`），是两个独立的可执行目标。
- 推理能力编译成动态库 `libcvmodeldeploy_deploy.so` 对外提供：库只负责模型加载和一次前向，输入输出用类型擦除的 `Tensor` 接口表达，不依赖 OpenCV，和具体任务（分类、检测等）无关。
- 图片预处理（`src/preprocess` → `libcvmodeldeploy_preprocess.so`）和结果后处理（`src/postprocess` → `libcvmodeldeploy_postprocess.so`）各是一个动态库，同样只提供基本能力，怎么串联由调用方决定。
- 模型库（`src/model` → `libcvmodeldeploy_model.so`）把"一个模型怎么用"统一成接口 `IModel`：`PrepareFrame` 接收内存像素视图与来源标识（`ImageInput`）并完成该模型的预处理，不耦合文件路径；`RunFrame` 对一帧做推理和后处理并返回结果；`ResNet50`、`YoloV8` 两个类实现这个接口，构造时加载模型。
- 并发组件（`src/core`）是只有头文件的模板。
- 两个程序共用的应用层代码（命令行解析、读图组装 `ImageInput`、用 `InferPipeline` 把 `PrepareFrame` / `RunFrame` 串成批量、结果打印）在 `src/app/AppCommon`，每个任务的 main 文件只负责构造对应的模型类并调用。

# 目录结构与文件用途

```text
CVModelDeploy/
├── assets/
│   ├── fishOne.jpg                # 分类测试图片 (构建时自动拷贝到 build 目录)
│   └── bus.jpg                    # 检测测试图片: Ultralytics 仓库的 bus.jpg, 宽 810 高 1080 (构建时也拷贝到 build 目录)
├── docs/
│   ├── CPP_STYLE_GUIDE.md         # C++ 编码规范
│   └── PERFORMANCE_HISTORY.md     # 性能优化过程记录
├── scripts/
│   ├── run_all.sh                 # 一键构建 + 运行: ctest 全部单测 + ResNet50Classify / YoloV8Detect 推理 (模型路径可选参数, 默认 build/model.onnx 与 build/yolov8n.onnx)
│   └── compare_yolo.py            # 效果验证 (纯 Python 无依赖): 逐图逐框对比两个 YOLO 标签目录 (Ultralytics save_txt 参考 vs YoloV8Detect --save-txt), 给出漏框 / 多框 / 坐标和分数漂移; --labels 时按 Ultralytics 8.4 的定义算 mAP, 与 yolo val 可直接对比
├── src/                           # 代码零注释, 组件说明见本树与 docs/
│   ├── app/                       # 应用层 (示例程序): 两个可执行目标 ResNet50Classify / YoloV8Detect + 内部静态库 app_common
│   │   ├── CMakeLists.txt         # app_common (STATIC) + ResNet50Classify + YoloV8Detect; 可执行文件输出到 build 根目录
│   │   ├── AppCommon.h            # 两个程序共用的应用层接口: CommandLine / Option (带值选项) / Flag (无值开关) / ParseArguments / RunSingle / RunBatch / Report / PrintBatch / RunModel; 不含 OpenCV
│   │   ├── AppCommon.cpp          # AppCommon 实现: 命令行解析与数值校验、目录参数展开为其中的图片文件 (不递归, 按名排序)、读图组装 ImageInput、RunSingle / RunBatch (用 InferPipeline 装配 IModel 的 PrepareFrame / RunFrame)、结果行与批量统计打印
│   │   ├── ClassifyMain.cpp       # 分类程序入口 (ResNet50 / ImageNet): 解析命令行 -> 构造 deploy::ResNet50 (构造时从 onnx 构建 engine) -> app::RunModel (单张直接推理, 多张批量)
│   │   └── DetectMain.cpp         # 检测程序入口 (YOLOv8 / COCO): 解析命令行 (--conf / --iou / --save-txt / --fp16 / --engine-cache-dir / --no-engine-cache / --opt-level / --no-cuda-graph / --gpu-preprocess) -> 构造 deploy::YoloV8 -> app::RunModel
│   ├── common/                    # 跨模块公共定义 (header-only)
│   │   ├── CommonDefine.h         # 通道数 (kChannelNum)、warmup 次数 (kWarmupRuns) 常量
│   │   ├── ImagenetLabels.h       # ImageNet-1k 1000 类标签表 (英文, ILSVRC2012 标准类序, constexpr string_view), 分类输出用
│   │   ├── CocoLabels.h           # COCO 80 类标签表 (标准类序, constexpr string_view), 检测输出为 80 类时使用
│   │   ├── Sha256.h              # 只有头文件的 SHA-256 (FIPS 180-4): Sha256 流式 Update / Hex、Sha256Hex、Sha256FileHex (1 MB 分块读文件), 给 engine 缓存算 onnx 内容哈希
│   │   ├── LetterboxInfo.h        # LetterboxInfo: letterbox 的缩放比例 (gain) 和补边 (left / top); 预处理写入、后处理读取; 放在 common 是为了预处理和后处理的头文件互不依赖
│   │   ├── CudaCheck.h            # CVMODELDEPLOY_CUDA_CHECK 宏: CUDA 调用失败抛 runtime_error
│   │   ├── Logger.h               # TensorRT ILogger 实现: WARNING 及以上输出, 进程级互斥锁保证多线程/多实例日志不交错
│   │   └── NvtxRange.h            # NVTX range RAII 封装: Nsight profiling 打标
│   ├── core/                      # 并发组件, 只有头文件 (.hpp), 没有单独的构建目标: 类声明和实现在同一个文件里, 不产出 .so
│   │   ├── BoundedQueue.hpp       # 有界阻塞队列 (流水线的 pipe): Push 返回 false 表示已关闭; Pop 返回 optional, 关闭且读完为 nullopt; Close 幂等, 已入队数据仍可读完
│   │   ├── ThreadPool.hpp         # 线程池: Submit 只收任务, 不返回值; WaitStop 跑完已排队任务、join 全部 worker, 再重抛最早提交的任务异常 (只抛一次); 之后 Submit 抛 logic_error; 析构同 WaitStop 但不抛
│   │   ├── PipeProducer.hpp       # 多线程生产端: 线程池执行 make_item, 返回 nullopt 表示跳过; 抛异常则 WaitStop 时重抛; 析构即中止; 队列类型是第二个模板参数, 默认 BoundedQueue<T>
│   │   ├── PipeConsumer.hpp       # 单线程消费端 (线程数为 1 的 ThreadPool): 循环 Pop 交给 handler; handler 抛异常则关闭管道, WaitStop 时原样重抛; 队列类型是第二个模板参数, 默认 BoundedQueue<T>
│   │   └── InferPipeline.hpp      # InferPipeline 类: SetPipe/SetProducer/SetConsumer -> Start -> Submit -> WaitStop
│   ├── preprocess/                # 图片预处理 -> libcvmodeldeploy_preprocess.so; 声明在 .h, 实现在 .cpp / .cu (不是模板); 依赖 OpenCV 和 CUDA (nvcc)
│   │   ├── CMakeLists.txt         # 共享库 cvmodeldeploy_preprocess (CXX + CUDA 两种语言)
│   │   ├── ImagePreprocess.h      # ImagePreprocess 类声明 (静态函数)
│   │   ├── ImagePreprocess.cpp    # ImagePreprocess: resize -> BGR2RGB -> CHW -> ImageNet 归一化, 输出 vector<float> (分类)
│   │   ├── Letterbox.h            # Letterbox 类声明 (静态函数): ScaledSize / Resize / ToBlob
│   │   ├── Letterbox.cpp          # Letterbox: ScaledSize 算等比缩放后的尺寸和补边 (CPU / GPU 预处理共用同一套几何), Resize 等比缩放 + 补 114 到正方形 (与 Ultralytics 逐像素一致), ToBlob 转 RGB CHW 并除以 255 输出 vector<float> (检测); 缩放比例和补边写进调用方传入的 LetterboxInfo, 后处理把框还原到原图要用
│   │   ├── GpuLetterbox.h         # GpuLetterbox 类声明: 构造给目标边长, Run 把 BGR Mat 直接变成写在显存里的 CHW float blob
│   │   ├── GpuLetterbox.cpp       # GpuLetterbox: 按 OpenCV resize 的公式算横纵插值系数表 (源图尺寸变了才重算), 图和系数表写进 pinned 缓冲一次 H2D, 再启动 kernel; 缓冲按需增长
│   │   ├── GpuLetterboxKernel.cuh # kernel 参数和启动函数声明
│   │   └── GpuLetterbox.cu        # 一个线程写一个输出像素: 双线性插值 + BGR->RGB + 除以 255 + HWC->CHW, 补边写 114/255; 与 CPU 路径 (cv::resize + ToBlob) 逐位相同
│   ├── postprocess/               # 结果后处理 -> libcvmodeldeploy_postprocess.so; 声明在 .h, 实现在 .cpp (不是模板); 依赖 OpenCV
│   │   ├── CMakeLists.txt         # 共享库 cvmodeldeploy_postprocess
│   │   ├── YoloDetect.h           # YoloDetect 类声明 (静态函数) 和 Detection
│   │   ├── YoloDetect.cpp         # YoloDetect: Decode 把 YOLOv8 检测头的输出 [1, 4 + classes, anchors] 解成 Detection 列表 (原图像素坐标 xyxy + 分数 + 类别下标), 输入是 std::span<const float>, 可以直接指向模型 pinned 输出缓冲; argmax 按 class 行顺序扫 (class-major), 阈值过滤和 NMS 规则与 Ultralytics 一致; ToLabelFile 把结果转成 Ultralytics save_txt 格式的标签文本 (class cx cy w h conf, 归一化, 5 位小数)
│   │   ├── Visualize.h            # Visualize 类声明 (静态函数)
│   │   └── Visualize.cpp          # Visualize: 画检测框和标签 (DrawDetections / DrawLabel), 类别配色 (ClassColor), 标签文本 (FormatLabel)
│   ├── model/                     # 模型库 -> libcvmodeldeploy_model.so: 统一接口 IModel, 每个模型一个类; 依赖 deploy / preprocess / postprocess 三个库
│   │   ├── CMakeLists.txt         # 共享库 cvmodeldeploy_model
│   │   ├── IModel.h               # PixelFormat / ImageView / ImageInput、纯接口基类 FrameBase / ResultBase、IModel 抽象类 (PrepareFrame / RunFrame); 只依赖标准库
│   │   ├── IModel.cpp             # FrameBase / ResultBase / IModel 三个析构函数的定义 (vtable 和 RTTI 留在库里)
│   │   ├── ModelHelper.h          # 库内部函数声明: RequireImageInput / RequireClassOutputShape / RequireDetectionOutputShape / InferFloat / InferFloatSpan / ToCvMatBgr / ValidateSaveDir / SaveAnnotated / SaveText (不对外)
│   │   ├── ModelHelper.cpp        # 输入输出形状校验、一次前向 (InferFloat: MakeTensorView -> Inference -> FromTensor<float> 拷出结果; InferFloatSpan: 收 vector blob 或现成的 TensorView -> InferViews, 返回指向模型 pinned 输出的 span, 下一次推理前有效)、ImageView 转 BGR Mat (零拷贝/深拷贝、RGB2BGR、padded step)、存图 (默认 .jpg、不覆盖已有文件)、存标签文本 (<stem>.txt、不覆盖已有文件)
│   │   ├── ResNet50.h             # ResNet50Config (img_size / engine / save_dir) / ResNet50Frame / ResNet50Result / ResNet50 类声明
│   │   ├── ResNet50.cpp           # ResNet50: 构造时校验参数并加载模型, 输出必须是 [1, 1000]; PrepareFrame = ImageView 转 BGR + ImagePreprocess 预处理, RunFrame = 推理 -> 取最大分量 -> 类名
│   │   ├── YoloV8.h               # YoloV8Config (img_size / conf / iou / max_det / engine / runtime / gpu_preprocess / save_dir / save_txt_dir; engine 是 EngineOptions: precision / builder_opt_level / engine_cache; runtime 是 RuntimeOptions: cuda_graph; gpu_preprocess 默认 false, 为 true 时预处理在 GPU 上做) / YoloV8Frame / YoloV8Result / YoloV8 类声明
│   │   └── YoloV8.cpp             # YoloV8: 构造时校验参数并加载模型 (engine / runtime 透传给 ModelDeploy::LoadModel, 并校验 precision 和 builder_opt_level 范围), 输出必须是 [1, 4 + 类别数, anchor 数]; PrepareFrame = ImageView 转 BGR + Letterbox 预处理 (gpu_preprocess 时只算缩放几何, 帧里带原图, 推理时由 GpuLetterbox 直接写进 engine 输入), RunFrame = 推理 (InferFloatSpan 零拷贝读 pinned 输出) -> YoloDetect::Decode -> 按 save_dir / save_txt_dir 存图 / 存标签
│   └── deploy/                    # 模型部署 -> libcvmodeldeploy_deploy.so (不依赖 OpenCV; 包含 core 和 Tensor 的头文件)
│       ├── CMakeLists.txt         # 共享库 cvmodeldeploy_deploy: 头文件路径 src 和 Threads 由这里传给单测和应用层
│       ├── Tensor.h               # Tensor 接口 (只有头文件): DType、TensorInfo、TensorView (on_device = true 表示 data 是显存, 作为输入时跳过 host 中转)、Tensor、MakeTensorView、FromTensor
│       ├── ModelDeploy.h          # 对外唯一入口 (PIMPL): Precision (kFP32 / kFP16)、EngineCacheOptions (enabled / dir)、EngineOptions (precision / builder_opt_level 0-5, 默认 3 / engine_cache)、RuntimeOptions (cuda_graph) 与 ModelDeploy 类, 不包含 OpenCV / TensorRT / CUDA 头 (cudaStream_t 只是前向声明); LoadedFromCache 报告本次 engine 是读的缓存还是新构建的, UsingCudaGraph 报告推理是否走捕获的 CUDA graph; Inference 返回持有数据的 Tensor, InferViews 返回指向 pinned 输出缓冲的 TensorView (下一次 Inference / InferViews 前有效, 省掉输出拷贝); Stream() 给出推理用的 CUDA stream, DeviceInputView(i) 给出第 i 个输入的 device 缓冲视图 (配合 on_device 输入, GPU 预处理直接写进去)
│       ├── ModelDeploy.cpp        # ModelDeploy 实现: 构造时创建 TensorRT 后端, 9 个方法原样转发
│       ├── EngineCache.h        # engine 缓存: EngineCacheKey (模型名 / onnx sha256 / 精度 / shape / GPU / TRT 版本 / builder 优化等级)、EngineCacheFileName、EngineCache (候选路径 / Load / Store)
│       ├── EngineCache.cpp      # 文件名拼接与清洗、候选目录 (指定目录; 或 <onnx 目录>/.cvmodeldeploy 再回退 ~/.cache/cvmodeldeploy, 可用 CVMODELDEPLOY_CACHE_DIR 覆盖)、原子写入 (tmp + rename, 多进程同时构建也只留完整文件)
│       ├── ModelDeployImpBase.h   # 后端纯接口: LoadModel (model_path / input_shapes / EngineOptions / RuntimeOptions) / InputInfos / OutputInfos / Inference / InferViews / LoadedFromCache / UsingCudaGraph / Stream / DeviceInputView
│       ├── ModelDeployImpTensorRT.h
│       └── ModelDeployImpTensorRT.cpp  # TensorRT 后端: LoadModel 先按缓存键 (onnx sha256 / 精度 / shape / GPU / TRT 版本 / 优化等级) 找 engine 文件, 找到且能反序列化就直接用, 失败则重新构建并覆盖; onnx 解析与构建 (FP32 用 kSTRONGLY_TYPED 建网, 精度严格等于 onnx; FP16 用弱类型建网 + kFP16 builder flag, I/O 张量保持 F32, 内部层由 builder 选 FP16 / FP32 tactic), 构建成功后原子写入缓存 (写失败只打印不报错)、按 I/O 张量枚举并分配缓冲、推理 (加载时记住当前 GPU, 推理前校验当前 GPU 与加载时的一致; Enqueue 共用校验, host 输入先拷进 pinned 缓冲再 H2D, 这一步在 graph 之外, on_device 输入直接用 (指针不是 engine 缓冲时补一次 D2D); 然后 cudaGraphLaunch 回放 warmup 后捕获的 graph (enqueueV3 + D2H 两个部分), 捕获失败或 RuntimeOptions::cuda_graph = false 时走 enqueueV3; Inference 把 pinned 输出拷进 Tensor, InferViews 直接返回 pinned 输出的视图)
├── test/                          # gtest 单元测试, 全部用例编进一个可执行文件 CVModelDeployTests; 子目录与 src/ 一一对应, 文件名 = test_ + 被测文件名 (标签表用表名)
│   ├── CMakeLists.txt             # 测试构建: 一个可执行目标 + ctest 注册
│   ├── main.cpp                   # 测试入口: InitGoogleTest + RUN_ALL_TESTS
│   ├── app/
│   │   └── test_AppCommon.cpp     # AppCommon: 命令行解析 (选项取值、无值开关、缺值、未知选项、重复选项、数值校验、目录参数展开为图片文件)、RunSingle / RunBatch / RunModel (真实测试图 + 假 IModel: 读图组装 ImageInput、缺失图报错/跳过、PrepareFrame 与消费端异常重抛、空指针报错、参数校验、输出分发), 不需要 GPU
│   ├── common/
│   │   ├── test_CocoLabels.cpp    # COCO 标签表: 长度、整表哈希守卫、首尾类名
│   │   ├── test_ImagenetLabels.cpp # ImageNet 标签表: 整表哈希守卫、长度与关键下标类名
│   │   ├── test_Logger.cpp        # Logger: 级别过滤、严重级别标签、多线程/多实例并发输出完整性
│   │   └── test_Sha256.cpp        # SHA-256: 标准测试向量 (空串 / abc / 55、56、64、1000 字节 / 二进制 1280 字节, 覆盖单块和双块填充边界)、分块 Update 与一次性结果一致、文件哈希与内容哈希一致、文件不存在抛异常
│   ├── core/
│   │   ├── test_BoundedQueue.cpp  # BoundedQueue: FIFO、满/空阻塞、Close 后排空与解阻塞、多生产者多消费者不丢
│   │   ├── test_InferPipeline.cpp # InferPipeline 类: 调用顺序约束、生产端/消费端/两端同时出错、析构中止、自定义队列、只移类型
│   │   ├── test_PipeConsumer.cpp  # PipeConsumer: 消费到流结束、handler 异常关闭管道并由 WaitStop 重抛、析构兜底、自定义队列类型
│   │   ├── test_PipeProducer.cpp  # PipeProducer: 入队与跳过、WaitStop 重抛首个异常、析构中止语义、管道已关闭时跳过任务、自定义队列类型
│   │   └── test_ThreadPool.cpp    # ThreadPool: WaitStop 跑完已排队任务、重抛最早提交的任务异常且只抛一次、之后 Submit 抛异常、并发 Submit 压力、析构
│   ├── deploy/
│   │   ├── test_EngineCache.cpp   # EngineCache (不需要 GPU): 文件名编码缓存键的每一部分并清洗非法字符 (空 shape 记为 static)、指定目录只有一个候选 / 默认先 onnx 目录再用户缓存目录 (CVMODELDEPLOY_CACHE_DIR、空值、HOME 未设置)、Store 后 Load 原样读回且不留临时文件、onnx 目录不可写时回退到用户缓存目录 / 指定目录不可写时放弃
│   │   ├── test_ModelDeploy.cpp   # ModelDeploy 门面 (真实后端, 加载之前的调用, 不需要 GPU): 各方法 (含 InferViews / Stream / DeviceInputView) 抛异常、非法 precision / builder_opt_level 在加载前被拒绝、加载前 LoadedFromCache / UsingCudaGraph 为 false、Precision 文本
│   │   ├── test_ModelDeployImpTensorRT.cpp # TensorRT 后端真机端到端: 单张/串行/流水线批量、LoadModel 与 input_shapes 校验、非法 precision / builder_opt_level、FP16 加载 (I/O 仍为 F32, 与 FP32 结果 top-1 一致且逐项误差在上限内)、InputInfos/OutputInfos、Inference 返回的 Tensor 结构、InferViews 与 Inference 结果一致 / 视图复用同一块 pinned 缓冲 (下一次调用后内容被覆盖) / 错误输入、DeviceInputView (graph 和 enqueueV3 两条路径: 设备输入与 host 输入结果逐位相同、指针稳定、越界 / 形状错误抛异常)、CUDA graph (默认开启, 回放结果与 enqueueV3 逐位相同、新输入每次都生效、InferViews 同样回放、输入校验照常; 关闭后 UsingCudaGraph 为 false)、engine 缓存 (首次构建落盘 / 再次加载命中且结果一致 / 损坏的缓存文件被重新构建覆盖 / FP32 与 FP16 各一个文件 / 优化等级 0 单独一个文件且越界值被拒绝 / 关闭缓存不写文件 / onnx 目录只读时回退到 CVMODELDEPLOY_CACHE_DIR)、错误输入 (需 GPU; 模型路径经 CVMODELDEPLOY_ONNX_MODEL 传入, 未设置自动跳过; 默认缓存落在 build/.cvmodeldeploy/, 首次运行构建 ResNet50 FP32 / FP16 各一次, 之后直接读缓存; engine 缓存用例在 /tmp 的临时目录里每次重新构建 5 次 engine (含 1 次 FP16、1 次优化等级 0); 多卡用例单卡机器自动跳过)
│   │   └── test_Tensor.cpp        # Tensor: 各 dtype 的字节宽度、shape 描述与元素个数、MakeTensorView 借用调用方缓冲 (on_device 默认 false)、FromTensor 往返与 dtype 不匹配
│   ├── model/
│   │   ├── test_ModelHelper.cpp   # ModelHelper: ImageView/ImageInput 默认值、ToCvMatBgr (kBGR8 零拷贝与深拷贝、kRGB8 转 BGR、padded step、非法视图校验)、save_dir 校验、存图默认补 .jpg / 不覆盖已有文件 / 拒绝非法 source_id、存标签文本 (命名 / 不覆盖 / 非法 source_id / 不可写目录)、加载前 RequireImageInput 抛异常、分类/检测输出形状校验 RequireClassOutputShape / RequireDetectionOutputShape (不需要 GPU)
│   │   ├── test_ResNet50.cpp      # ResNet50: 配置默认值 (engine / runtime)、结果文本 (含/不含 source_id、含 note)、构造参数校验、save_dir 指向文件、模型文件不存在 (不需要 GPU); 真机端到端 PrepareFrame / RunFrame (kBGR8 / kRGB8 / padded step / 空 source_id / 非法输入)、错误的帧类型、批量 (需 GPU, 模型路径经 CVMODELDEPLOY_ONNX_MODEL 传入, 未设置自动跳过)
│   │   └── test_YoloV8.cpp        # YoloV8: 配置默认值 (engine / runtime / gpu_preprocess)、结果文本 (0 / 1 / 多个目标、含/不含 source_id、含 note、坐标取整)、构造参数校验 (img_size / conf / iou / max_det 的临界值和 NaN、非法 precision / builder_opt_level)、save_dir / save_txt_dir 指向文件、模型文件不存在 (不需要 GPU); 真机端到端 PrepareFrame / RunFrame (kBGR8 / kRGB8 / padded step / 空 source_id / 非法输入)、错误的帧类型、批量、--save-txt 端到端、FP16 与 FP32 的检测框逐项对照 (坐标 3 px / 分数 0.03 以内)、gpu_preprocess 与 CPU 路径的检测框逐位相同 (帧只带原图、blob 为空; 不配 save_dir 时不写任何文件) (需 GPU, 模型路径经 CVMODELDEPLOY_YOLO_ONNX 传入, 未设置自动跳过, engine 缓存在 build/.cvmodeldeploy/)
│   ├── postprocess/
│   │   ├── test_Visualize.cpp     # Visualize: 配色循环、标签文本、标签不出图、超宽文本缩小、白色文字、小数坐标取整、越界框裁剪、空图异常 (不需要 GPU)
│   │   └── test_YoloDetect.cpp    # YoloDetect: 取最大类别 (最高分在任意一行、多类并列取最小下标、单类别输出)、span 输入 (大缓冲中的子区间、长度不符)、置信度和 IoU 的边界、同类/跨类抑制、排序、max_det、max_nms 上限、letterbox 还原与裁剪、参数校验、ToLabelFile 文本格式 (不需要 GPU); 真机端到端用例对照 Ultralytics 的参考框 (需 GPU, 模型路径经 CVMODELDEPLOY_YOLO_ONNX 传入, 未设置自动跳过)
│   └── preprocess/
│       ├── test_ImagePreprocess.cpp # ImagePreprocess: BGR->RGB/CHW 布局、ImageNet 归一化、坏路径异常 (不需要 GPU)
│       ├── test_Letterbox.cpp     # Letterbox: 等比缩放与补边位置、奇数像素归哪一侧、放大/缩小、缩放尺寸取整 (四舍六入五取偶)、线性插值、ToBlob 的 RGB/CHW/255、非连续 Mat、空图和坏参数异常、ScaledSize 的缩放几何 (横图 / 竖图 / 方图 / 退化尺寸抛异常) (不需要 GPU)
│       └── test_GpuLetterbox.cpp  # GpuLetterbox: 目标边长与非法参数、18 种源图尺寸 x 3 种目标边长与 CPU 路径 (cv::resize + ToBlob) 逐位相同 (含放大、缩小、1 像素宽 / 高、4K、退化尺寸两边都抛异常)、bus.jpg 与 padded step、缓冲增长后不残留上一张大图的像素 (需 GPU, 无 CUDA 设备自动跳过)
├── .clang-format                  # Google 风格 (2 空格缩进, 行宽 100, 关闭 SortIncludes 与 FixNamespaceComments)
├── .github/
│   └── workflows/
│       └── ci.yml                 # GitHub Actions CI: Ubuntu 24.04 构建 + CPU 单元测试
├── .gitignore                     # 忽略 build/、*.engine、.cvmodeldeploy/、third_party/
├── CMakeLists.txt                 # 主构建: 四个共享库 (cvmodeldeploy_deploy、cvmodeldeploy_preprocess、cvmodeldeploy_postprocess、cvmodeldeploy_model; core 是 header-only) + 两个示例程序 + 单测开关 CVMODELDEPLOY_BUILD_TESTS; 工程启用 CXX + CUDA 两种语言, CMAKE_CUDA_ARCHITECTURES 默认 native
├── LICENSE                        # MIT 开源许可证
└── README.md
```


# 快速运行

1、环境及相关依赖

- Ubuntu 24.04.5 LTS
- Cuda Driver 615.71.09
- CUDA Toolkit 13.2
- TensorRT 10.16.1.11-1+cuda13.2
- OpenCV 4.6.0
- GTest 1.14 (libgtest-dev; 单测开关 CVMODELDEPLOY_BUILD_TESTS=ON 时必需)
- CMake 3.28 及以上（`CMakeLists.txt` 第 1 行的最低版本；CUDA Toolkit 要带 nvcc：`GpuLetterbox.cu` 由 nvcc 编译，工程启用 CXX + CUDA 两种语言，`CMAKE_CUDA_ARCHITECTURES` 默认 `native` 即本机 GPU 的计算能力，交叉编译时 `-DCMAKE_CUDA_ARCHITECTURES=89` 或 `75;86;89`）

2、下载代码

```git
git clone https://github.com/codingmin/CVModelDeploy.git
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
./YoloV8Detect /path/to/yolov8n.onnx images/ --save-txt runs/cpp              # 目录展开为其中的图片, 每张图一个 YOLO 标签文件存到 runs/cpp
./YoloV8Detect /path/to/yolov8n.onnx bus.jpg --fp16                            # FP16 engine (I/O 仍为 FP32), 默认 FP32
./YoloV8Detect /path/to/yolov8n.onnx bus.jpg --fp16 --opt-level 5              # builder 优化等级 5 (更多 tactic, 构建慢几倍, 本机 FP16 推理再快约 6%); 默认 3
./YoloV8Detect /path/to/yolov8n.onnx bus.jpg --no-engine-cache               # 每次都从 onnx 重新构建; 默认构建一次后缓存在 <onnx 目录>/.cvmodeldeploy
./YoloV8Detect /path/to/yolov8n.onnx bus.jpg --no-cuda-graph                  # 每帧走 enqueueV3; 默认 warmup 后捕获成 CUDA graph 回放
./YoloV8Detect /path/to/yolov8n.onnx bus.jpg --fp16 --gpu-preprocess          # 预处理在 GPU 上做并直接写进 engine 输入, 结果与默认路径逐位相同, 整帧再省约 0.8 ms
```

# engine 缓存

TensorRT 从 onnx 构建 engine 很慢 (本机 ResNet50 FP32 约 15 s, yolov8n FP32 约 40 s, FP16 约 150 s), `LoadModel` 默认把构建结果落盘, 下次直接反序列化 (yolov8n 约 0.3 s)。

- 文件名编码了全部构建输入: `<模型名>.<fp32|fp16>.<shape, 多输入用 - 连接>.<sm版本_GPU名>.trt<版本>.opt<builder 优化等级>.<onnx sha256 前 16 位>.engine`, 例如 `yolov8n.fp16.1x3x640x640.sm89_NVIDIA_GeForce_RTX_4060.trt10_16_1.opt3.a1b2c3d4e5f60718.engine`。换了 onnx 内容、精度、输入尺寸、GPU、TensorRT 版本都会自动重新构建, 不会误用旧文件。
- 位置: 默认 `<onnx 所在目录>/.cvmodeldeploy/`, 该目录不可写时回退到 `~/.cache/cvmodeldeploy/` (可用环境变量 `CVMODELDEPLOY_CACHE_DIR` 指定); 代码里 `EngineCacheOptions::dir` 指定目录时只用该目录, 不可写就放弃缓存 (只打印一行提示, 不影响推理)。`YoloV8Detect --engine-cache-dir DIR` 对应这个字段。
- 关闭: `EngineCacheOptions::enabled = false` 或 `YoloV8Detect --no-engine-cache`, 每次都从 onnx 构建, 不读写任何文件。
- builder 优化等级: `EngineOptions::builder_opt_level` (0-5, 默认 3, TensorRT 的默认值) / `YoloV8Detect --opt-level N`, 不同等级是不同的 engine, 缓存文件名里 `opt<N>` 区分。5 让 builder 穷举 tactic, 构建时间明显变长 (yolov8n FP32 40 s -> 198 s, FP16 154 s -> 515 s), 效果见 PERFORMANCE_HISTORY 优化 8: FP16 推理 -0.18 ms, FP32 没有收益, 所以默认仍是 3, 只在 FP16 且目标机器上实测有收益时打开。
- 读到的文件反序列化失败 (文件损坏、TensorRT 版本不符) 会重新构建并覆盖它; 写入先写 `.tmp.<pid>` 再 rename, 多个进程同时构建同一模型也只会留下完整的文件。
- `ModelDeploy::LoadedFromCache()` 返回本次 engine 是读的缓存 (true) 还是新构建的 (false); 日志里 `LoadModel: engine cache <路径>` / `engine cached: <路径>` 也能看出。
- 同一份 engine 的输出是逐位可复现的, 不同次构建的 engine 输出在 1e-4 量级上有抖动 (见 PERFORMANCE_HISTORY 优化 5), 要对比精度先让两边用同一个缓存文件。
- 清理: 删除 `.cvmodeldeploy/` 目录或 `~/.cache/cvmodeldeploy/` 即可, 下次运行重新构建。

# CUDA Graph

默认开启：`LoadModel` 在 warmup 之后把一帧的 GPU 工作（`enqueueV3` 的全部 kernel、输出 D2H）用 `cudaStreamBeginCapture` 捕获成一个 CUDA graph，之后每帧只调一次 `cudaGraphLaunch`。输入 H2D 在 graph launch 之前单独提交（GPU 预处理直接写显存的输入不需要它，见下一节）。yolov8n 有 177 个 kernel，逐个 launch 的 CPU 开销和 kernel 之间的空转约 0.12~0.16 ms，捕获后这部分消失（PERFORMANCE_HISTORY 优化 9）。

- 捕获用 `cudaStreamCaptureModeThreadLocal`，只限制当前线程，流水线里其他线程的推理不受影响。
- 输入输出都是固定的 pinned / device 缓冲：host 输入每帧先拷进 pinned 缓冲再 H2D 到 device 缓冲，D2H 节点每次回放都写回当前 pinned 输出缓冲，所以换输入不需要重新捕获；结果与 `enqueueV3` 逐位相同（单测对照）。
- 输入是 device 内存时（`TensorView::on_device = true`，`ModelDeploy::DeviceInputView` 给出的视图）跳过 pinned 中转和 H2D，graph 回放时 kernel 直接读 device 缓冲里的新内容。
- 捕获或实例化失败（engine 含运行时分配、数据依赖的 shape 等 TensorRT 不支持捕获的情况）只打印一行 `CUDA graph capture failed ... using enqueueV3`，自动退回逐帧 `enqueueV3`，不影响结果。
- 关闭：`RuntimeOptions::cuda_graph = false` 或 `YoloV8Detect --no-cuda-graph`；`ModelDeploy::UsingCudaGraph()` 返回当前是否在回放 graph。
- 输入校验（数量 / 形状 / dtype / 空指针、当前 GPU 与加载时一致）仍在 CPU 侧每帧执行，与是否用 graph 无关。

# GPU 预处理

默认路径的预处理全在 CPU 上：`cv::resize` 约 0.30 ms、BGR->RGB / 除以 255 / HWC->CHW 约 0.44 ms、再把 4.9 MB 的 float blob 拷进 pinned 缓冲并 H2D 约 0.25 ms，合计约 1.0 ms，是 CUDA Graph 之后整帧里第二大的开销（PERFORMANCE_HISTORY 优化 10）。`YoloV8Config::gpu_preprocess = true` / `YoloV8Detect --gpu-preprocess` 把这一段搬到一个 CUDA kernel 里：

- `Letterbox::ScaledSize` 算缩放尺寸和补边，CPU / GPU 两条路径共用同一套几何，后处理还原框用的 `LetterboxInfo` 不变。
- `GpuLetterbox` 按 OpenCV 4.6 `cv::resize` INTER_LINEAR 的整数公式（2048 定点系数、边界钳位、`nearbyint` 取整）在 CPU 上算好横纵两组插值系数，源图尺寸不变时复用；图像和系数写进 pinned 缓冲，一次 H2D，kernel 里一个线程写一个输出像素：双线性插值 + BGR->RGB + 除以 255 + HWC->CHW，补边写 114/255。
- 输出直接写进 engine 的输入 device 缓冲：`ModelDeploy::DeviceInputView(0)` 给出这块缓冲的 `TensorView`（`on_device = true`），`InferViews` 看到设备输入就跳过 pinned 中转和 H2D；kernel 在 `ModelDeploy::Stream()` 上排在 graph 之前，同一帧内顺序执行。
- 结果与 CPU 路径逐位相同：单测对 18 种源图尺寸 x 3 种目标边长（放大、缩小、1 像素宽 / 高、4K）逐字节比对 blob；coco128 的 128 个标签文件 FP32 / FP16 都与 CPU 路径完全一致。
- 整帧耗时：FP16 2.46 -> 1.57 ms/iter（-36%），FP32 3.32 -> 2.40（-28%）；走 `YoloV8` 类整帧 FP16 2.44 -> 1.63（-33%）。

默认关闭，需要 nvcc（工程已启用 CUDA 语言，`CMAKE_CUDA_ARCHITECTURES` 默认 `native`）。`--save-dir` 仍然可用：帧里带原图，画框存图照常。

# 效果验证 (YOLOv8)

验证 C++ 部署 (letterbox + TensorRT + 解码 + NMS) 与 Ultralytics 的 onnx 推理是否一致：`yolo predict` 对同一批图生成参考标签，`YoloV8Detect --save-txt` 生成 C++ 标签，`scripts/compare_yolo.py` 逐图逐框比对。

1、参考标签（用 onnx 而不是 .pt：.pt 预测默认 `auto=True` 矩形 letterbox，onnx 是正方形 640，与 C++ 一致）

```bash
yolo predict model=yolov8n.onnx source=images/ imgsz=640 conf=0.25 iou=0.7 save_txt=True save_conf=True project=runs/ref name=conf025
```

输出 `runs/ref/conf025/labels/<stem>.txt`，每行 `class cx cy w h conf`（归一化），空结果不写文件。

2、C++ 标签（conf / iou / imgsz 必须与参考一致；已存在的 .txt 不覆盖，重跑请换目录）

```bash
./YoloV8Detect /path/to/yolov8n.onnx images/ --save-txt runs/cpp_conf025 --save-dir runs/vis_conf025
```

3、比对（`--labels` 给出真值目录时同时计算 mAP，`--names` 给出数据集 yaml 以显示类名）

```bash
python3 scripts/compare_yolo.py runs/ref/conf025/labels runs/cpp_conf025 --labels datasets/coco128/labels/train2017 --names coco128.yaml
```

退出码 0 一致 / 1 有差异 / 2 输入错误。框匹配规则：同类且（IoU >= 0.90 或归一化中心距 <= 0.005），报告漏框 / 多框 / 中心与分数漂移的最大值和均值；漂移均值接近最大值说明是系统性偏移，均值远小于最大值是数值抖动。mAP 按 Ultralytics 8.4 的定义计算（按置信度排序的贪心 IoU 匹配、COCO 101 点 AP、P/R 取平均 F1 最大的置信度），可直接与同一批图的 `yolo val` 对比。

coco128 实测（128 张，FP32，TensorRT 默认 TF32）：

| 对比项 | Ultralytics onnx | C++ | 说明 |
| --- | --- | --- | --- |
| 逐框 conf 0.25 | 649 框 | 648 框，匹配 648，漏 1，多 0 | 漏的是 conf 0.267 的 chair，框有抖动 |
| 匹配框漂移 | 最小 IoU 0.9446，中心最大 0.0043 / 均值 0.000058，分数最大 0.0072 / 均值 0.0006（归一化） | | 均值远小于最大值，是随机抖动不是系统偏移 |
| mAP50 conf 0.25 | 0.480（`yolo val` 0.486） | 0.480 | 与 val 的差来自 predict 与 val 对 letterbox 补边的取整方式不同，亚像素级 |
| mAP50 conf 0.001 | 0.595（`yolo val` 0.609） | 0.594 | 两边 mAP 差 0.001 |
| `--fp16` mAP50 conf 0.001 | FP32 0.594 | FP16 0.595 | FP16 对 FP32：648 vs 650 框、646 匹配，中心漂移最大 0.0078 / 分数 0.018，漏 / 多的 6 个框都在 conf 0.25 边界上 |
| `--gpu-preprocess` 标签 | | 与默认路径逐字节相同 | FP32 / FP16 各 128 个标签文件 `diff -r` 为空，上表数字不变 |

两点注意：对比 mAP 时两边都用 `conf=0.001`（`yolo val` 的默认值），工作阈值会截掉低分框使 mAP 偏低；conf 0.001 下低分框分数几乎相等，NMS 顺序不同会让逐框比对出现大量漏框 / 多框，逐框比对只在 0.25 这类工作阈值下有意义。真值目录里没有对应图片的标签文件会被忽略（`yolo val` 只对给定图片计分），脚本会打印提示。

工业数据用同样的流程：数据按 YOLO 格式标注后把 `--labels` / `--names` 换成自己的目录和数据集 yaml；没有标注时只做逐框比对。


# 结果展示
<img width="810" height="1080" alt="bus" src="https://github.com/user-attachments/assets/2e5eaf5a-1c4c-4863-b9ff-5d62d278625b" />
<img width="1280" height="1280" alt="fishOne" src="https://github.com/user-attachments/assets/0a80f5c3-53d9-4d1c-9681-0da8d7e79b52" />

# 参考

https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/c-api-docs.html



