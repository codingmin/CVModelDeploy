# C++ 编码规范（初版）

> 参考：[Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html)、[C++ Core Guidelines](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines)
>
> 适用范围：本项目全部 C++/CUDA 代码。规范基于 Google 风格裁剪，结合本项目（TensorRT 推理部署）的实际做了明确偏离，偏离项见第 1 节。
>
> 状态：初版（v0.1），欢迎评审提意见；对规范本身的修改需先改本文件再改代码。

## 1. 与 Google 规范的偏离项（本项目明确不采纳的部分）

| # | Google 规范 | 本项目约定 | 原因 |
|---|---|---|---|
| D1 | 禁止异常 | **允许异常**，不可恢复错误用 `throw` | 存量代码已大量使用 `std::runtime_error`，全面改返回码代价过高 |
| D2 | 行宽 80 列 | **行宽上限 100 列** | 现代显示器与 CUDA 长签名下 80 过于局促 |
| D3 | 成员变量尾下划线 `name_` | **`m_` 前缀**（如 `m_engine`） | 与存量代码一致，且一眼区分成员/局部 |
| D4 | 文件名 snake_case（`my_class.cc`） | **文件名与主类同名 PascalCase**（`ModelDeployImpTensorRT.cpp`）；头文件扩展名 `.h`，声明在 `.h`、实现在 `.cpp`（不是模板的代码都拆开）；只有头文件的模块（`src/core` 并发组件，全是模板）例外用 `.hpp`（实现在头文件里）；单测目录按 `src/` 子目录一一对应，文件名 `test_` + 被测文件名（`test/core/test_ThreadPool.cpp`、`test/deploy/test_ModelDeployImpTensorRT.cpp`） | 沿用现状，文件即类 |
| D5 | 局部变量 snake_case，禁匈牙利前缀 | **新代码 snake_case，不使用匈牙利前缀**；存量文件保持原样、触碰到时渐进迁移 | 避免无意义的大面积 diff |
| D6 | 缩进 2 空格 | **新代码 2 空格、禁止 Tab**；存量 tab 文件迁移期保持原样 | 同 D5 |

除上表外，一律遵循 Google 规范。

## 2. 总原则

1. **可读性第一**：代码首先给人读，其次给编译器。禁止炫技式写法。
2. **一致性高于个人偏好**：与存量文件风格冲突时，改该文件内的代码遵循存量风格；新文件遵循本规范。
3. **RAII 管理一切资源**：内存、CUDA 资源、句柄一律用对象生命周期管理，禁止裸 `new`/`delete`/`malloc`/`free` 管理所有权。
4. **先测量后优化**：性能相关修改必须附 profile 数据（nsys/ncu），禁止凭感觉优化；优化后必须复测验证。

## 3. 命名规范

| 元素 | 规则 | 正例 | 反例 |
|---|---|---|---|
| 类型/类/结构体/枚举 | PascalCase | `ModelDeployImpTensorRT`, `BoundedQueue` | `model_deploy` |
| 函数/方法 | PascalCase | `LoadModel()`, `Inference()`, `GetMaxValueIndex()` | `load_model()` |
| 局部变量/参数 | snake_case，不用匈牙利前缀 | `input_dims`, `output_count` | `strModelPath`, `vecFloatOutput` |
| 成员变量 | `m_` + snake_case（偏离项 D3） | `m_engine`, `m_input_count` | `engine_`, `pEngine` |
| 常量（含 enum 值） | `k` + PascalCase | `kMaxBatchSize`, `kInvalid` | `MAX_BATCH_SIZE` |
| 宏 | 尽量不用；必须时全大写+项目前缀 | `LLMDEPLOY_CUDA_CHECK` | `CHECK`（易冲突） |
| 命名空间 | snake_case | `namespace deploy {}` | `namespace Deploy {}` |
| 布尔量 | 语义化 is/has/can 前缀 | `is_initialized`, `has_cached_engine` | `flag1`, `bResult` |

```cpp
// ✅ 新代码
size_t output_count = 1;
for (int32_t i = 0; i < dims.nbDims; ++i) {
  output_count *= dims.d[i];
}

// ❌ 新代码禁止（匈牙利前缀 + 驼峰）
size_t szOutputCount = 1;
```

## 4. 头文件

### 4.1 #define 保护宏

格式 `<项目>_<文件名大写>_H_`，**禁止下划线开头**（`_XXX_H_` 中的前导下划线是保留标识符）：

```cpp
#ifndef LLMDEPLOY_MODEL_DEPLOY_IMP_TENSOR_RT_H_   // ✅
#define LLMDEPLOY_MODEL_DEPLOY_IMP_TENSOR_RT_H_
...
#endif

#ifndef _MODEL_DEPLOY_IMP_TENSOR_RT_H_            // ❌ 前导下划线是保留的
```

`.hpp` 文件的保护宏同样以 `_H_` 结尾（`LLMDEPLOY_INFER_PIPELINE_H_`）。

### 4.2 include 顺序

本文件对应的头文件 → C 系统头 → C++ 标准库 → 其他库（OpenCV/TensorRT/CUDA）→ 本项目头，各组间空行：

```cpp
#include "deploy/ModelDeployImpTensorRT.h"   // ① 对应头文件（验证自包含）
#include <cuda_runtime.h>                    // ② C 系统
#include <cstddef>
#include <memory>
#include <string>
#include <vector>
#include <NvInfer.h>                         // ③ 第三方库
#include "common/Logger.h"                   // ④ 本项目
#include "deploy/ModelDeployImpBase.h"
```

- 测试文件没有一一对应的头文件时，被测组件的头文件放在"对应头文件"位置；其余本项目头按字母序排在本项目组。

### 4.3 其他规则

- 头文件必须自包含（单独编译它应通过）。
- 禁止在**头文件**中 `using namespace`；.cpp 中尽量避免，函数内 using 可接受。
- 内联函数只在小型（≤10 行）且热点场景使用。例外：只有头文件的模块（`src/core`）类和函数模板整体写在头文件里，成员函数和函数模板隐式 inline，不受行数限制。
- 前向声明可用但不要滥用（能用 include 就 include，除非明确为了减编译依赖）。

## 5. 类与结构体

```cpp
class ModelDeployImpTensorRT : public ModelDeployImpBase {
public:
  ModelDeployImpTensorRT() = default;
  ~ModelDeployImpTensorRT();                      // 有资源释放就不能 =default

  // 不需要拷贝的类显式删除（存量做法，保持）
  ModelDeployImpTensorRT(const ModelDeployImpTensorRT&) = delete;
  ModelDeployImpTensorRT& operator=(const ModelDeployImpTensorRT&) = delete;

  void LoadModel(const std::string& model_path,
                 const std::vector<std::vector<int64_t>>& input_shapes) override;

private:
  void InitInferenceResources(nvinfer1::ICudaEngine& engine);   // 私有方法在前
  // ... 成员函数 ...

  std::shared_ptr<nvinfer1::ILogger> m_logger;  // 数据成员最后
};
```

- 单参数构造函数必须 `explicit`。
- 类内声明顺序：`public` → `protected` → `private`；每组内：类型别名 → 常量 → 构造/析构 → 方法 → 数据成员。
- 初始化列表顺序必须与成员声明顺序一致（编译器 `-Wreorder` 会查）。
- 需要析构/拷贝/移动中任意一个时，五者全部显式定义（或 delete）。
- 继承默认 `public`，虚函数一律 `override` 关键字标注。

## 6. 函数

- 参数顺序：**输入在前，输出在后**。
- 大对象传 `const&`；小对象（≤16 字节或标准容器视图）按值传；需要修改的输出用指针或返回值。
- **优先返回值而非输出参数**（C++17 RVO/move 语义下返回更高效且清晰）：

```cpp
// ✅ 返回值
std::vector<float> Inference(const std::vector<float>& input_image);

// ❌ 输出参数（除非高频热路径实测证明必要）
void Inference(const std::vector<float>& input_image, std::vector<float>* output);
```

- 单个函数不超过 ~60 行；嵌套不超过 4 层，超过就拆分。
- 虚函数禁止默认参数。
- 谨慎使用函数重载，避免仅参数为引用/值之别的重载。

## 7. 现代 C++（C++20）使用规则

### 7.1 智能指针

```cpp
// ✅ 默认 unique_ptr；确需共享所有权才 shared_ptr；用 make_ 系列
auto context = std::make_unique<IExecutionContext>(...);
m_engine = std::shared_ptr<ICudaEngine>(...);

// ❌ 禁止
ICudaEngine* p = new ICudaEngine(...);   // 裸指针持有所有权
std::auto_ptr<T> p;                       // 已删除的类型
```

- 裸指针只表示"不拥有"（观察者/出参），禁止 `delete` 别人给你的指针。
- 函数间传递所有权用 `unique_ptr` 按值移动。

### 7.2 其他

- `auto`：类型显然（迭代器、`make_unique` 结果）时用；接口边界和数值类型慎用（`auto x = foo() / 2` 掩盖类型错误）。
- `const`/`constexpr` 能加则加；编译期常量用 `constexpr` 不用 `#define`。
- 遍历用 range-for；需要下标参与逻辑时才用下标循环。
- 强制转换只用 `static_cast`/`reinterpret_cast`（尽量不用）/`dynamic_cast`（仅确需 RTTI 时），**禁止 C 风格 `(T)x`**。

## 8. 错误处理（偏离 Google：允许异常）

- **不可恢复/违反契约**：抛异常，消息带上下文（函数名、期望值、实际值）：

```cpp
if (input_image.size() != m_input_count) {
  throw std::runtime_error("ModelDeployImpTensorRT::Inference: input size mismatch: expect " +
                           std::to_string(m_input_count));
}
```

- **可恢复/可预期的失败**（如用户传错路径）：也可抛异常，由调用方决定如何处理——本项目统一以异常为主。
- 析构函数、`noexcept` 函数内**禁止抛异常**。
- 不吞异常：catch 后必须处理、记录或重新抛出，禁止空 catch。

## 9. CUDA / TensorRT 专项规范（本项目核心）

### 9.1 CUDA 错误检查

每次 CUDA Runtime API 调用必须检查返回值，统一用检查宏：

```cpp
#define LLMDEPLOY_CUDA_CHECK(call)                                          \
  do {                                                                      \
    cudaError_t err__ = (call);                                             \
    if (err__ != cudaSuccess) {                                             \
      throw std::runtime_error(std::string(#call) + " failed: " +           \
                               cudaGetErrorString(err__));                  \
    }                                                                       \
  } while (0)

LLMDEPLOY_CUDA_CHECK(cudaMalloc(&m_d_input, bytes));
LLMDEPLOY_CUDA_CHECK(cudaStreamSynchronize(m_stream));
```

### 9.2 GPU 资源生命周期（血的教训，见 profile 分析）

- 设备内存、流、事件、ExecutionContext 等**初始化一次、全程复用**，或用 RAII 类封装。
- **禁止在推理热路径里** `cudaMalloc`/`cudaFree`/`cudaStreamCreate`/`cudaStreamDestroy`（隐式同步 + 毫秒级开销）。
- `cudaFreeHost`/`cudaFree` 同理，只在析构和确需扩容时调用。

```cpp
// ❌ 每次调用创建销毁
void Inference() {
  cudaStream_t stream;
  cudaStreamCreate(&stream);
  cudaMalloc(&d_in, bytes);
  ...
  cudaFree(d_in);
  cudaStreamDestroy(stream);
}

// ✅ 成员资源初始化一次
void ModelDeployImpTensorRT::InitInferenceResources(nvinfer1::ICudaEngine& engine) { /* 一次性创建 */ }
```

### 9.3 主机-设备传输

- 高频路径一律 **pinned 内存 + `cudaMemcpyAsync`**；禁止高频同步 `cudaMemcpy`（它走 legacy 默认流，会隐式同步全部阻塞流——曾导致"4KB 拷贝耗时 85ms"）。
- 需要等待结果时用 `cudaStreamSynchronize` 显式表达，不要依赖隐式语义。

### 9.4 Kernel

- 命名：`<动作>_<含义>Kernel`，如 `PreprocessBgrKernel`。
- 入口参数加 `__restrict__`，边界检查必须存在。
- 优先融合（fuse）：一次数据加载完成 resize+格式转换+归一化（当前为 CPU 实现，GPU kernel 化后按此原则融合），减少中间缓冲。

### 9.5 TensorRT

- engine 落盘缓存暂不提供（2026-12-10 移除）：`LoadModel` 每次从 onnx 构建，engine 只在内存里。加载 / 保存 engine 是 TensorRT 专属能力，不放进后端通用接口；等上线需要缩短启动时间或接入第二个后端时再加，届时缓存文件名、失效判断和重建仍放应用层。
- 优化 profile 只建固定 shape（kMIN = kOPT = kMAX）：ONNX 输入带动态维度时，`LoadModel` 必须传 `input_shapes`。
- 优化 profile 的 shape 范围收窄到真实业务范围；禁止全维度 1→2048 这类范围（会触发 conv 回退 generic 核，慢约 50 倍，且 builder 无告警）。
- 所有 TRT 日志走统一的 `MyLogger`。

### 9.6 性能修改流程

1. `nsys profile` 获取基线 → 2. 单变量修改 → 3. 复测对比（同一指标）→ 4. 数据贴进 commit/文档。
- 看内核名判断异常：名字含 `generic`、sm 前缀比显卡老（sm50 跑在 sm86 卡上）、`_ffma_` 无 Tensor Core，都是回退/低效信号。

## 10. 注释

- **代码零注释**（2026-11-30 起全库执行，存量注释已全部移除）。
- 说明性内容一律放 README 目录树与 `docs/`；命名自解释；决策过程写进 commit message，不落代码。
- 新代码默认不添加任何注释；本节取代旧版"统一 `//`、统一英文、解释为什么"的注释规范。

## 11. 格式

- 缩进：新代码 **2 空格**，禁止 Tab（偏离项 D6）。
- 行宽 100 列。
- 所有 `if/for/while` **必须带大括号**（即使单行）——比 Google 略严，避免悬挂歧义：

```cpp
// ✅
if (img.empty()) {
  throw std::runtime_error("empty image");
}
// ❌
if (img.empty()) throw std::runtime_error("empty image");
```

- 函数定义：返回类型与函数名同行，`{` 换行置行首；控制语句 `{` 与语句同行；`else` 换行：
```cpp
bool InitInferenceResources()
{
  if (!m_context) {
    return false;
  }
  else {
    ...
  }
}
```
- switch 的每个 case 必须有 `break` 或显式 `FALLTHROUGH` 注释；default 必须存在。
- 指针/引用贴合类型还是变量不强求（`float* p` 或 `float *p`），**同一文件内保持一致**。

## 12. 工具链

- **clang-format**：仓库提供 `.clang-format`（Google 基础 + 行宽 100），提交前格式化。全部 C++ 文件已经格式化干净，没有 tab 缩进的存量文件。
- `.clang-format` 自带的 `SortIncludes: true` 和 Google 风格的 `FixNamespaceComments` 与第 4.2 节的 include 顺序、零注释约定不一致（会调整 include 分组、自动加 `// namespace` 注释）。格式化时用一份关掉这两项的配置副本：`clang-format --style=file:<副本路径>/.clang-format`。
- **clang-tidy / cpplint**：建议后续接入 CI，初版不强制。
- 构建：目标名见 README 目录树（`llmdeploy_deploy` / `llmdeploy_preprocess` / `llmdeploy_postprocess` / `llmdeploy_model` 四个共享库、`app_common` 静态库、`ResNet50Classify` / `YoloV8Detect` 示例程序、`LLMDeployTests` 单测）；`src/core` 只有头文件，没有 CMake 目标，用到它的目标把 `src` 加进头文件路径即可；其余模块链接对应的库，头文件路径和 OpenCV 依赖由库目标传递；新源文件加进所在目录的 `CMakeLists.txt`；CUDA 源文件（.cu）需 `project(... CXX CUDA)`。

## 13. Code Review 自检清单

- [ ] 资源（CUDA/TRT/内存）是否初始化一次复用，热路径有无 malloc/free/create/destroy？
- [ ] 每个 CUDA 调用是否检查了错误？
- [ ] 高频传输是否 pinned + async？同步语义是否显式？
- [ ] 异常消息是否带上下文？析构/noexcept 内是否无抛出？
- [ ] 命名是否符合第 3 节？头文件保护宏是否无前导下划线？
- [ ] 性能修改是否附了 profile 数据？
- [ ] 新代码是否 2 空格、100 列内、大括号齐全？

## 14. 参考

- Google C++ Style Guide: https://google.github.io/styleguide/cppguide.html
- C++ Core Guidelines: https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines
- CUDA C++ Programming Guide: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
