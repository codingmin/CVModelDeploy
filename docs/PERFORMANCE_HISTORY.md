
整个推理过程做过四个优化，按时间顺序是：固定输入shape、warmup、多线程读取解码、FP16 推理。

| 优化 | 提交 | 解决的问题 | 效果 |
|---|---|---|---|
| 1、固定输入shape | [28be0c4](https://github.com/codingmin/CVModelDeploy/commit/28be0c4490b1e3d5e80e28b544c91a0f68fd2d4b)（2026-11-07） | profile范围过大，卷积回退到generic kernel | 推理阶段约81ms降到约1.6ms |
| 2、warmup | [c3bfe14](https://github.com/codingmin/CVModelDeploy/commit/c3bfe14a8ce5cd071d5701b6e916086fa1fb5a93)（2026-11-08） | 前几次推理明显偏慢 | 第一次推理约50ms的一次性开销移到LoadModel里 |
| 3、多线程读取解码 | [9fda5dc](https://github.com/codingmin/CVModelDeploy/commit/9fda5dc989273af2eb57640b0987e9b19e22d317)（2026-11-27） | 单线程imread解码成为批量推理的瓶颈 | 32张图片约202ms降到约61~75ms |
| 4、FP16 推理（opt-in） | perf-yolov8 分支，2026-12-22 | GPU 以 FP32/TF32 跑，Tensor Core 利用率 4.8%，kernel 受带宽和延迟限制 | 单张 inference 阶段 2.64 ms -> 1.77 ms（-31%），整帧 5.05 ms -> 4.17 ms（-16%）；检测框与 FP32 的差：归一化中心 ≤ 0.008、分数 ≤ 0.02，coco128 mAP50 持平（0.594 vs 0.595） |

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
- 测量工具 `yolo_prof_driver`（仓库外的 profiling 目录，用法见分析文档第 8 节）：帧已在内存（`--read once`），50 次迭代，每轮从 onnx 构建 engine；`--mode stage` 拆成 resize / toBlob / inference / decode 四个 NVTX 阶段，`--mode model` 走仓库 `YoloV8` 类（PrepareFrame / RunFrame）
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
