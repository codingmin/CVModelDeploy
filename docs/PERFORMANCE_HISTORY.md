
整个推理过程做过三个优化，按时间顺序是：固定输入shape、warmup、多线程读取解码。每个优化按同样的顺序展开：优化前性能、nsys调查截图、结果分析和优化策略、优化后性能、原理分析。

| 优化 | 提交 | 解决的问题 | 效果 |
|---|---|---|---|
| 1、固定输入shape | [28be0c4](https://github.com/codingmin/LLMDeploy/commit/28be0c4490b1e3d5e80e28b544c91a0f68fd2d4b)（2026-11-07） | profile范围过大，卷积回退到generic kernel | 推理阶段约81ms降到约1.6ms |
| 2、warmup | [c3bfe14](https://github.com/codingmin/LLMDeploy/commit/c3bfe14a8ce5cd071d5701b6e916086fa1fb5a93)（2026-11-08） | 前几次推理明显偏慢 | 第一次推理约50ms的一次性开销移到LoadModel里 |
| 3、多线程读取解码 | [9fda5dc](https://github.com/codingmin/LLMDeploy/commit/9fda5dc989273af2eb57640b0987e9b19e22d317)（2026-11-27） | 单线程imread解码成为批量推理的瓶颈 | 32张图片约202ms降到约61~75ms |

三个优化有先后依赖：先让GPU算得快（优化1），再处理第一次推理慢（优化2）；GPU侧快了约50倍之后，CPU侧读图解码才暴露成新的瓶颈（优化3）。

环境和模型：

- AMD Ryzen 7 9700X（8核16线程）+ RTX 4060（8GB，计算能力8.9）
- Ubuntu 24.04.5，CUDA 13.2，TensorRT 10.16.1，OpenCV 4.6.0
- 模型：onnx-community/resnet-50-ONNX，输入pixel_values（1x3x224x224），输出logits
- 测试图片：fishOne.jpg，1280x1280，250285字节
