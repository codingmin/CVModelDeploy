
整个推理过程做过九个优化，按时间顺序是：固定输入shape、warmup、多线程读取解码、FP16 推理、Decode argmax 改 class-major、输出零拷贝、engine 缓存、builder 优化等级可配、CUDA Graph。

| 优化 | 提交 | 解决的问题 | 效果 |
|---|---|---|---|
| 1、固定输入shape | [28be0c4](https://github.com/codingmin/CVModelDeploy/commit/28be0c4490b1e3d5e80e28b544c91a0f68fd2d4b)（2026-11-07） | profile范围过大，卷积回退到generic kernel | 推理阶段约81ms降到约1.6ms |
| 2、warmup | [c3bfe14](https://github.com/codingmin/CVModelDeploy/commit/c3bfe14a8ce5cd071d5701b6e916086fa1fb5a93)（2026-11-08） | 前几次推理明显偏慢 | 第一次推理约50ms的一次性开销移到LoadModel里 |
| 3、多线程读取解码 | [9fda5dc](https://github.com/codingmin/CVModelDeploy/commit/9fda5dc989273af2eb57640b0987e9b19e22d317)（2026-11-27） | 单线程imread解码成为批量推理的瓶颈 | 32张图片约202ms降到约61~75ms |
| 4、FP16 推理（opt-in） | perf-yolov8 分支，2026-12-22 | GPU 以 FP32/TF32 跑，Tensor Core 利用率 4.8%，kernel 受带宽和延迟限制 | 单张 inference 阶段 2.64 ms -> 1.77 ms（-31%），整帧 5.05 ms -> 4.17 ms（-16%）；检测框与 FP32 的差：归一化中心 ≤ 0.008、分数 ≤ 0.02，coco128 mAP50 持平（0.594 vs 0.595） |
| 5、Decode argmax 改 class-major | perf-yolov8 分支，2026-12-22 | 每个 anchor 跨 80 行取最大分数，相邻读取相隔 33.6 KB，672k 次访问几乎全部缓存未命中 | decode 阶段 1.65 ms -> 0.25 ms（min，-85%），FP16 整帧 4.17 ms -> 2.95 ms（-29%）；对同一输出张量检测结果逐位相同 |
| 6、输出零拷贝（InferViews） | perf-yolov8 分支，2026-12-22 | 输出在 CPU 侧拷 2 次、每次迭代新分配 2 块 2.8 MB 缓冲 | inference 阶段 -0.23 ms（同一时间窗 A/B），FP16 整帧 2.84 ms -> 2.53 ms（-11%）；结果不变 |
| 7、engine 缓存 | perf-yolov8 分支，2026-12-22 | 每次启动都从 onnx 构建 engine：yolov8n FP32 40 s、FP16 154 s | `YoloV8Detect` 启动 40.2 s -> 0.45 s（FP32）、154.1 s -> 0.34 s（FP16）；每帧耗时不变 |
| 8、builder 优化等级可配 | perf-yolov8 分支，2026-12-22 | builder 默认等级 3 按 启发式 选 tactic，不一定是更快的 kernel（trtexec 实测 opt5 GPU 时间 -7%） | FP16 inference 阶段 1.78 -> 1.60 ms（min，-10%），整帧 2.82 -> 2.65 ms（median，-6%）；FP32 没有收益；默认仍为 3，`--opt-level 5` 按需打开 |
| 9、CUDA Graph | perf-yolov8 分支，2026-12-22 | 177 个 kernel 逐个 launch，CPU launch 开销和 kernel 间空转约 0.12~0.16 ms | FP16 inference 阶段 1.63 -> 1.47 ms（min，-10%），整帧 2.65 -> 2.50（-5.5%）；FP32 整帧 -3.5%；结果与 enqueueV3 逐位相同 |

前三个优化有先后依赖：先让GPU算得快（优化1），再处理第一次推理慢（优化2）；GPU侧快了约50倍之后，CPU侧读图解码才暴露成新的瓶颈（优化3）。优化4起是 YOLOv8 在 Nsight 分析（[分析文档](/home/dai/Desktop/dai/docs/AI/CVModelDeploy-YOLOv8-Nsight瓶颈分析与优化方案-2026-12-21.md)）基础上按瓶颈逐项做的，下面逐项记录原理和实测。

环境和模型：

- AMD Ryzen 7 9700X（8核16线程）+ RTX 4060（8GB，计算能力8.9）
- Ubuntu 24.04.5，CUDA 13.2，TensorRT 10.16.1，OpenCV 4.6.0
- 模型：onnx-community/resnet-50-ONNX，输入pixel_values（1x3x224x224），输出logits
- 测试图片：fishOne.jpg，1280x1280，250285字节

## YOLOv8 优化记录（perf-yolov8 分支，2026-12）

依据 Nsight Systems / Nsight Compute 的瓶颈分析（[分析文档](/home/dai/Desktop/dai/docs/AI/CVModelDeploy-YOLOv8-Nsight瓶颈分析与优化方案-2026-12-21.md)），按"收益 / 改动量"逐项优化，每项一个提交。

环境和基线：

- 同上机器；模型 yolov8n.onnx（Ultralytics 官方导出，FP32，`images` [1,3,640,640] -> `output0` [1,84,8400]）；图片 bus.jpg 810x1080
- 测量工具 `yolo_prof_driver`（仓库外的 profiling 目录，用法见分析文档第 8 节）：帧已在内存（`--read once`），50 次迭代，每轮从 onnx 构建 engine（优化 7 之后改为读 `build/.cvmodeldeploy/` 下的缓存，构建结果相同，每帧耗时不受影响）；`--mode stage` 拆成 resize / toBlob / inference / decode 四个 NVTX 阶段，`--mode model` 走仓库 `YoloV8` 类（PrepareFrame / RunFrame）
- GPU 被桌面占用，单轮数字有 ±3% 抖动，偶尔出现整轮翻倍的离群值；对比时同一段时间内交替测，每档 3 轮，看 min / median，不看 mean
- 精度验证：coco128（128 张）用 `YoloV8Detect --save-txt` 导出标签，`scripts/compare_yolo.py` 逐框对照 Ultralytics onnx 推理，并用真值算 mAP50（README"效果验证"）
- 基线（优化 3 之后）：stage 5.05 / 5.07 ms/iter（min / median）= resize 0.31 + toBlob 0.44 + inference 2.64 + decode 1.65；model 4.97 / 5.03 = PrepareFrame 0.76 + RunFrame 4.21

### 4、FP16 推理（opt-in，`--fp16`）

问题：`LoadModel` 用 `kSTRONGLY_TYPED` 建网，精度严格等于 onnx 的 FP32，卷积走 TF32 tensor core。ncu 看到 Tensor Core 活跃只有 4.8%，59% 的 GPU 时间是 latency-bound；trtexec 对比 FP16 0.857 ms vs TF32 1.678 ms。

原理：builder 允许 FP16 tactic 后卷积走 FP16 tensor core，权重和激活的访存量减半，对小 batch 的带宽 / 延迟受限型网络收益最大。做法是弱类型建网（去掉 `kSTRONGLY_TYPED`）加 `BuilderFlag::kFP16`：I/O 张量保持 onnx 里的 F32，内部每层由 builder 在 FP16 / FP32 tactic 里选最快的，所以 `InferFloat` / 解码不用改。

改动：`ModelDeploy::LoadModel(path, shapes, precision)`，`Precision::{kFP32, kFP16}`，FP32 仍走强类型（与之前逐位一致）；`YoloV8Config::precision` 透传；`YoloV8Detect --fp16`（`AppCommon` 新增无值开关 `Flag`）。非法 precision 在加载前抛 `invalid_argument`。`BuilderFlag::kFP16` 在 TRT 10.12 起标记 deprecated（官方推荐强类型 + FP16 onnx），但对 FP32 onnx 开 FP16 它仍是唯一途径，这一处单独关掉警告。

实测（ms/iter，min / median）：

| 档 | FP32 | FP16 | 变化 |
|---|---|---|---|
| stage：inference | 2.64 / 2.65 | 1.77 / 1.81 | -0.83，-31% |
| stage：整帧 | 5.05 / 5.07 | 4.17 / 4.29 | -0.78，-15% |
| model：RunFrame | 4.21 / 4.25 | 3.38 / 3.42 | -0.84，-20% |
| model：整帧 | 4.97 / 5.03 | 4.17 / 4.20 | -0.80，-16% |

resize / toBlob / decode 不变（decode 1.65 已经成为最大的单项，下一步处理）。收益与分析预期（-0.8 ms）一致；比 trtexec 的 -49% 小一些，因为 inference 阶段里还有 H2D / D2H 拷贝和 launch 开销不随精度变。

精度：coco128 上 FP16 与 FP32 用同一套 `--save-txt` 输出逐框对比（`compare_yolo.py`，conf 0.25）：648 vs 650 框，646 匹配，漏 2 / 多 4 全是分数在 0.251~0.254 的阈值边界框；匹配框最小 IoU 0.907，归一化中心漂移最大 0.0078 / 均值 0.00016，分数漂移最大 0.018 / 均值 0.0014（FP32 对 Ultralytics 的抖动是 0.0043 / 0.00006 和 0.007 / 0.0006，FP16 大约是它的 3 倍，均值远小于最大值，仍是随机抖动不是系统偏移）。mAP50（conf 0.001，真值）：FP32 0.594，FP16 0.595；conf 0.25 时 0.480 vs 0.483。ResNet50 的 logits 在 fishOne.jpg 上 FP16 对 FP32 最大逐项差 0.046，top-1 相同。

代价：FP16 engine 的构建时间明显变长（本机 yolov8n 约 150 s，FP32 约 40 s，builder 要在 FP16 / FP32 tactic 里逐层挑选），这是后面做 engine 缓存（优化 7）的直接原因；默认保持 FP32，`--fp16` 显式开启。

### 5、Decode argmax 改 class-major

问题：`output0` [1, 84, 8400] 是 class-major 布局，每个类别一行 8400 个分数。原来的 `SelectCandidates` 按 anchor 遍历，对每个 anchor 跨 80 行找最大分数：相邻两次读取相隔 8400 x 4 B = 33.6 KB，一个 anchor 的 80 次读取落在 80 条不同的缓存行上，8400 x 80 = 672k 次访问几乎全部 L1 / L2 未命中（分数矩阵 2.7 MB 超过 L2，命中 L3 也要十几 ns）。decode 的 1.65 ms 里绝大部分是访存等待，不是计算，所以换更快的方式遍历同一块内存就能拿到收益。

原理：改成按 class 遍历：每一行 8400 个分数顺序读，硬件预取有效；对每个 anchor 维护 `best_scores` / `best_classes` 两个 8400 长度的数组，用严格大于才替换。总比较次数不变（672k），访存从 672k 次随机访问变成 80 条顺序流。tie 语义与原来一致：class 仍按 0..79 顺序处理，分数相同取最小的 class；候选仍按 anchor 顺序输出，后面的 `stable_sort` 结果相同，所以对同一个输出张量检测结果逐位相同，`Decode` 的接口和行为都没变。

验证：新旧实现对 40 组随机 + 对抗输出（每组 8400 anchor x 80 类，含 2000 对完全相等的分数、500 个阈值边界值 0.25）用 `%a` 十六进制浮点打印逐字节比较，12000 个检测框完全一致。单测新增 `DecodeFindsTheBestClassAmongManyRowsAndTiesToTheLowest`（最高分在第 79 行、多类并列取最小下标）、`DecodeHandlesASingleClassOutput`（只有 1 类时 class 循环为空）。

实测（ms/iter，FP16 档；优化 4 之后的各档沿用上一步记录的 min / median，decode 当时只记了单值）：

| 档 | 优化 4 之后 | 优化 5 之后 | 变化 |
|---|---|---|---|
| stage：decode | 1.65 | 0.25 / 0.35 | -1.40，-85% |
| stage：整帧 | 4.17 / 4.29 | 2.95 / 3.01 | -1.22，-29% |
| model：RunFrame | 3.38 / 3.42 | 2.15 / 2.24 | -1.23，-36% |
| model：整帧 | 4.17 / 4.20 | 2.84 / 2.98 | -1.33，-32% |

FP32 档同比例：stage 整帧 5.05 -> 4.18，model 整帧 4.97 -> 4.13（decode 同样 0.25 / 0.38）。decode 现在是四个阶段里最小的一项（0.25 ms，和 resize 一个量级），剩下的整帧时间里 inference 约 1.9 ms（含 H2D / D2H 拷贝）、toBlob 0.44 ms、resize 0.30 ms；这一轮测的 inference 比上一轮慢 0.15~0.35 ms（FP16 1.92 vs 1.77，FP32 3.00 vs 2.64），是桌面占用 GPU 的抖动，和 decode 改动无关。

精度：coco128 上用同一套 `--save-txt` 导出，与优化 4 之后的 FP32 导出相比：649 vs 648 框，648 匹配，漏的 1 个是 conf 0.266 的阈值边界框；中心漂移最大 0.00075 / 均值 0.000009，分数漂移最大 0.001 / 均值 0.0001，mAP50 0.480 vs 0.480。这点差异不来自 decode（同一张量逐位相同），而是每次运行都从 onnx 重新构建 engine，TensorRT 的 tactic 选择基于计时、两次构建出的 kernel 不完全一样，输出本身在 1e-4 量级抖动；这也是后面做 engine 缓存（优化 7）的原因之一，缓存后同一份 engine 的结果可以逐位复现。

### 6、输出零拷贝（`InferViews`）

问题：`Inference` 的路径里输出在 CPU 侧被拷了两次：D2H 到 pinned 缓冲后 `tensor.data.assign` 拷进 `Tensor`，`FromTensor<float>` 再拷进 `vector`；输入还多一次 `vector` -> pinned 的 `memcpy`（4.9 MB）。微基准（本机，缓冲复用）：4.9 MB vector -> pinned 0.085 ms，2.8 MB pinned -> vector 0.055 ms，看起来输出两次拷贝只有 0.1 ms 量级；但在真实循环里每次迭代都新分配两块 2.8 MB 缓冲（glibc 对大于 128 KB 的分配走 mmap，释放即还给内核，下一次又是缺页清零的新页），再加拷贝对 cache 的冲刷，实际开销比微基准大一倍左右。

原理：`ModelDeploy::InferViews(inputs)` 返回指向 pinned 输出缓冲的 `TensorView`（dtype / shape / data），不拷贝；视图在下一次 `Inference` / `InferViews` 之前有效。`YoloDetect::Decode` 改收 `std::span<const float>`（`vector` 仍可直接传），`YoloV8::RunFrame` 用 `InferFloatSpan` 直接在 pinned 缓冲上解码。`Inference` 保留（ResNet50 路径和需要持有结果的调用方），两者共用 `Enqueue`（校验 / H2D / enqueueV3 / D2H / 同步），`Warmup` 也改走 `InferViews`。

输入那次 `memcpy`（4.9 MB，0.085 ms）这次没动：跳过它要么让每帧 blob 用 pinned 内存（`cudaMallocHost` 每帧几十到上百微秒，流水线里多帧同时在飞又不能共用一块），要么直接从 pageable 内存做 H2D（驱动内部还是会先拷到 staging 缓冲）。GPU 预处理（优化 10）把预处理直接写到显存后这次拷贝自然消失。

验证：单测 `InferViewsAliasesThePinnedOutputUntilTheNextCall`（视图与 `Inference` 结果一致；再次调用返回同一块缓冲且内容被新结果覆盖；`Inference` 也会覆盖视图）、`InferViewsRejectsBadInputsLikeInference`（空 / null / 形状 / dtype 错误的报错带 `InferViews` 上下文）、`DecodeAcceptsASpanIntoALargerBuffer`（大缓冲中的子区间与 `vector` 结果逐项一致，长度不符抛 `invalid_argument`）、门面 `InferViewsBeforeLoadModelThrows`；YOLO / ResNet 真机端到端全部通过（bus 参考框、FP16 对 FP32 逐项对照不变）。

实测（ms/iter，FP16 档，min / median）：

| 档 | 优化 5 之后 | 优化 6 之后 | 变化 |
|---|---|---|---|
| model：RunFrame | 2.15 / 2.24 | 1.82 / 1.84 | -0.33，-18% |
| model：整帧 | 2.84 / 2.98 | 2.53 / 2.58 | -0.31，-11% |
| stage：整帧 | 2.95 / 3.01 | 2.60 / 2.80 | -0.35，-12% |

前后两轮不是同一时间段，GPU 抖动混在里面（FP32 档的 inference 这一轮 2.40 vs 上一轮 3.00），所以又用 driver 的 `--owned-output`（强制走 `Inference` + `FromTensor` 的老路径）在同一时间窗交替跑了 3 对，FP32 档 stage 模式：

| 路径 | inference | decode | 整帧 |
|---|---|---|---|
| 老路径（拷进 vector） | 2.63 / 2.63 | 0.26 / 0.27 | 3.73 / 3.74 |
| `InferViews` 零拷贝 | 2.39 / 2.40 | 0.29 / 0.29 | 3.45 / 3.45 |
| 变化 | -0.23 | +0.03 | -0.28，-7.7% |

decode 在 pinned 内存上直接读（0.29）和读 `vector`（0.26）差 0.03 ms，在抖动范围内；这一项净收益约 0.2~0.3 ms，整帧 -8% ~ -12%。

### 7、engine 缓存

问题：`LoadModel` 每次都从 onnx 构建 engine，本机 yolov8n FP32 约 40 s、FP16 约 154 s（ResNet50 FP32 约 15 s、FP16 约 26 s）。单帧耗时与此无关，但每次改参数、重启进程、跑一遍单测都要重新等；分析文档第 6.6 节的结论是构建一次落盘，之后直接反序列化。

原理：`IBuilder::buildSerializedNetwork` 返回的序列化 blob 可以用 `IRuntime::deserializeCudaEngine` 直接加载，yolov8n 约 0.3 s。关键是缓存文件名要编码全部构建输入，少任何一项都可能误用旧文件：

- 模型名 + onnx 内容的 SHA-256 前 16 位（文件改了内容就变，与文件名无关）
- 精度 `fp32` / `fp16`
- 输入 shape，`1x3x640x640`，多输入用 `-` 连接，不指定 shape 的静态模型记 `static`
- GPU：`sm89_NVIDIA_GeForce_RTX_4060`（engine 与计算能力和 GPU 型号绑定）
- TensorRT 版本：`trt10_16_1`（不同版本的序列化格式不保证兼容）
- builder 优化等级：`opt3`（优化 8 做成配置项，缓存键已预留）

例如 `yolov8n.fp16.1x3x640x640.sm89_NVIDIA_GeForce_RTX_4060.trt10_16_1.opt3.b2bc52f40e8e1c53.engine`。

行为：

- 默认写到 `<onnx 所在目录>/.cvmodeldeploy/`，该目录不可写时回退到 `~/.cache/cvmodeldeploy/`（环境变量 `CVMODELDEPLOY_CACHE_DIR` 可覆盖）；`EngineCacheOptions::dir` 指定目录时只找、只写这一处。
- `EngineCacheOptions::enabled = false` / `YoloV8Detect --no-engine-cache` 完全关闭，不读不写任何文件。
- 读到的文件反序列化失败（损坏、TensorRT 版本不符）就重新构建并覆盖它；写入先写 `.tmp.<pid>` 再 rename，多个进程同时构建同一模型也只会留下完整的文件。
- 写失败只打印一行提示，不影响推理。

改动：`deploy/EngineCache.{h,cpp}`（缓存键、文件名、候选目录、原子写入）、`common/Sha256.h`（只有头文件的 SHA-256，FIPS 180-4）、`ModelDeploy::LoadModel(path, shapes, precision, engine_cache)` 与 `LoadedFromCache()`，`YoloV8Config` / `ResNet50Config` 透传 `engine_cache`，`YoloV8Detect --engine-cache-dir / --no-engine-cache`。

精度：同一个 engine 文件反序列化后的输出与首次构建逐位相同（单测用 1e-6 对照 1000 个 logits，多次运行差值恒为 0）。不同次构建的 engine 之间不保证逐位一致：builder 按实测耗时选 tactic，两次构建可能选到不同的 kernel。ResNet50 FP32 两次构建的 logits 最大绝对差三次运行分别是 0 / 0.0017 / 0.0037，top-1 不变；单测上限设 0.02（FP16 对 FP32 实测 0.046，上限 0.25）。要对比精度先让两边用同一个缓存文件，这也是优化 5 里 coco128 标签出现 1e-4 级差异的来源。

验证：`test_Sha256.cpp`（标准向量、分块 Update、文件哈希）、`test_EngineCache.cpp`（文件名清洗、候选目录、Store 后 Load、只读目录回退）、真机 `EngineCacheStoresThenReloadsAndRebuildsACorruptFile` / `EngineCacheKeepsPrecisionsApartAndCanBeDisabled` / `EngineCacheFallsBackToTheUserCacheDirWhenTheModelDirIsReadOnly`；YOLO / ResNet 端到端不变。单测本身受益明显：`YoloV8Test.EndToFp16StaysCloseToFp32Detections` 190.6 s -> 0.18 s，`LoadModelFp16KeepsFloatIoAndStaysCloseToFp32` 26.1 s -> 0.8 s（第二次运行起读 `build/.cvmodeldeploy/`）。

实测（`YoloV8Detect`，整个进程的墙钟时间，含 warmup 和一张图，各 2 次）：

| 档 | 每次从 onnx 构建（`--no-engine-cache`） | 读缓存 |
|---|---|---|
| FP32 | 40.58 / 40.20 s | 0.45 / 0.45 s |
| FP16 | 154.13 / 154.16 s | 0.34 / 0.34 s |

每帧耗时不变：driver FP16 档 stage 2.62 ms/iter、model 2.66，与优化 6 之后一致。这一项只影响启动时间。

代价：磁盘占用（yolov8n FP32 18 MB / FP16 8 MB，ResNet50 FP32 108 MB / FP16 49 MB），`.cvmodeldeploy/` 已加进 `.gitignore`；读到的缓存反序列化后第一次 enqueue 还要加载 kernel，这是 0.3~0.4 s 里的一部分。

### 8、builder 优化等级可配（`--opt-level`）

问题：`IBuilderConfig::setBuilderOptimizationLevel` 一直用默认的 3，builder 按启发式选 tactic；分析文档 5.1 节 trtexec 实测 FP16 下等级 5 的 GPU 时间再少 6~7%，但构建时间明显变长，要等优化 7 的缓存落地才有实用价值。

原理：等级越高 builder 多做几件事：更多融合 / 消去 reformat 的优化 pass，更广的 tactic 搜索范围，等级 5 还会按实测耗时穷举。对 yolov8n 这种 177 个 kernel、三分之一是胶水 kernel 的网络，机会在于融合掉一部分逐元素 kernel 和 reformat。

改动：`EngineOptions::builder_opt_level`（0~5，默认 3），`LoadModel(path, shapes, EngineOptions)` 把精度、优化等级、缓存选项收进一个结构体，`YoloV8Config::engine` / `ResNet50Config::engine` 透传；`YoloV8Detect --opt-level N`。越界值在构建前抛 `invalid_argument`。缓存键里本来就有 `opt<N>`，不同等级各一个文件。

验证：门面 `LoadModelRejectsUnsupportedOptimizationLevelBeforeLoading`（-1 / 6 被拒绝、不碰文件）、`YoloV8Test.ConstructorRejectsInvalidConfigValues` 加了 builder_opt_level 的 -1 / 6 / 100、真机 `BuilderOptimizationLevelGetsItsOwnCacheFile`（等级 0 的 engine 单独一个 `.opt0.` 文件，第二次从缓存读，结果仍是正确的 top-1，越界值不写文件）。

构建时间（yolov8n，本机）：FP32 等级 3 约 40 s -> 等级 5 约 198 s；FP16 154 s -> 515 s。只构建一次，之后走缓存。

精度（coco128 对 Ultralytics onnx 参考，128 张）：FP16 等级 3 匹配 642 / 漏 7 / 多 2，分数漂移最大 0.024，mAP50 0.483；FP16 等级 5 匹配 644 / 漏 5 / 多 2，分数漂移最大 0.025，mAP50 0.484；FP32 0.480。等级 5 与等级 3 的 FP16 直接对比：641 框匹配，分数漂移最大 0.012，差异都在置信度 0.25~0.37 的边界框上，属于换 tactic 后的正常抖动。

实测（ms/iter，min / median，每档 3 轮，同一时间窗内 3 / 5 交替）：

| 档 | 等级 3 | 等级 5 | 变化 |
|---|---|---|---|
| FP16 stage：inference | 1.78 / 1.80 | 1.60 / 1.61 | -0.19，-10% |
| FP16 stage：整帧 | 2.78 / 2.79 | 2.61 / 2.67 | -0.17，-6% |
| FP16 model：RunFrame | 2.05 / 2.09 | 1.86 / 1.91 | -0.19，-9% |
| FP16 model：整帧（6 轮） | 2.79 / 2.82 | 2.63 / 2.65 | -0.17，-6% |
| FP32 stage：inference | 2.66 / 2.77 | 2.79 / 2.85 | +0.13，+3% |
| FP32 model：整帧（7 轮） | 3.69 / 3.83 | 3.93 / 3.95 | +0.24，+6% |

FP16 下收益与 trtexec 的数字一致；FP32（TF32 强类型建网）没有收益，交替测量里等级 5 稳定慢 3~6%。builder 是按构建时的实测耗时选 tactic 的，搜索范围大不等于选得更好，GPU 被桌面占用时构建期的计时噪声很大。所以默认等级保持 3，只在 FP16 且目标机器上实测有收益时打开 `--fp16 --opt-level 5`；换机器后缓存键不同，会重新构建一次，收益要在那台机器上重新测。

### 9、CUDA Graph

问题：每帧 `enqueueV3` 逐个提交 177 个 kernel，加 H2D / D2H 两次拷贝。nsys 里 kernel 之间有 258 μs 的空转，CPU 侧 launch 开销在单帧尺度上也不可忽略；分析文档 5.1 节 trtexec 实测 FP16 下开 CUDA Graph 再省约 0.1 ms。

原理：输入输出都是加载时分配好的固定缓冲（pinned host + device），一帧的 GPU 工作与上一帧完全同构，可以在 warmup 后用 `cudaStreamBeginCapture` 把 `cudaMemcpyAsync(H2D)`、`enqueueV3`、`cudaMemcpyAsync(D2H)` 捕获成一个 graph，之后每帧只调一次 `cudaGraphLaunch`：驱动一次性提交整张图，CPU launch 开销和 kernel 间空转都消失。graph 里的 memcpy 节点每次回放都重新读当前 pinned 缓冲的内容，所以换输入不需要重新捕获；`Enqueue` 的校验和"拷进 pinned 缓冲"仍在 CPU 侧每帧执行。

改动：`RuntimeOptions::cuda_graph`（默认 true），`LoadModel(path, shapes, EngineOptions, RuntimeOptions)`，`YoloV8Config::runtime` / `ResNet50Config::runtime` 透传，`YoloV8Detect --no-cuda-graph`；`ModelDeploy::UsingCudaGraph()` 报告当前是否在回放 graph。捕获用 `cudaStreamCaptureModeThreadLocal`，只限制捕获线程，流水线里其他线程的推理不受影响。捕获或实例化失败（engine 含运行时分配、数据依赖的 shape 等 TensorRT 不支持捕获的情况）打印一行提示后退回逐帧 `enqueueV3`，不影响结果。析构先销毁 graph exec，再释放缓冲和 stream。

验证：真机 `CudaGraphReplaysNewInputsAndMatchesEagerOutputs`（同一个 engine 文件开 / 关 graph 各加载一次，同一张图输出逐位相同；全零输入两边也逐位相同且与图片输入不同，证明回放读到的是新输入；同一输入再次回放结果不变；`InferViews` 同样走 graph；输入校验照常抛异常），门面 `UsingCudaGraphIsFalseBeforeLoadModel`，YOLO / ResNet 配置默认值；全部真机用例在 graph 开启下通过（22 次捕获全部成功，ResNet50 82 个 kernel + 13 个 memset 节点，yolov8n 177 个）。

实测（ms/iter，min / median，每档 3 轮，同一时间窗内 graph / enqueueV3 交替，builder 等级 3）：

| 档 | enqueueV3 | CUDA Graph | 变化 |
|---|---|---|---|
| FP16 stage：inference | 1.63 / 1.64 | 1.47 / 1.53 | -0.16 / -0.11，-10% / -7% |
| FP16 stage：整帧 | 2.65 / 2.66 | 2.50 / 2.52 | -0.15 / -0.14，-5.5% |
| FP16 model：RunFrame | 1.90 / 1.93 | 1.78 / 1.78 | -0.12 / -0.15，-7% |
| FP16 model：整帧 | 2.65 / 2.61 | 2.49 / 2.49 | -0.16 / -0.12，-5% |
| FP32 stage：inference | 2.42 / 2.42 | 2.30 / 2.35 | -0.12 / -0.07，-3% |
| FP32 model：整帧 | 3.44 / 3.46 | 3.32 / 3.34 | -0.12 / -0.12，-3.5% |

与等级 5 叠加（FP16，model 模式，3 轮）：等级 5 + enqueueV3 整帧 2.58 / 2.61，等级 5 + graph 2.40 / 2.46，再省 0.14 ms。两档精度下节省的都是 0.12~0.16 ms，与分析文档预估的 launch gap 一致；GPU 纯计算时间不受影响，所以 FP32 整帧的相对收益更小。

过程中踩的坑：第一版在 `cudaStreamEndCapture` 之后先把 graph 销毁再 `cudaGraphInstantiate`，报 `invalid argument`；用独立的 nvcc 小程序（纯 kernel、以及反序列化 ResNet50 engine 后捕获 `enqueueV3`）确认捕获和实例化本身都没问题，才定位到是自己的顺序错误。
