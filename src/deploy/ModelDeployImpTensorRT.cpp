#include "deploy/ModelDeployImpTensorRT.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "NvInfer.h"
#include "NvOnnxParser.h"

#include "common/CudaCheck.h"
#include "common/CommonDefine.h"
#include "common/Sha256.h"
#include "deploy/EngineCache.h"

namespace deploy {

namespace {

constexpr size_t kWorkspaceBytes = 1ULL << 30;

std::string Describe(const nvinfer1::Dims& dims) {
  return ToString(std::vector<int64_t>(dims.d, dims.d + dims.nbDims));
}

bool HasDynamicDim(const nvinfer1::Dims& dims) {
  for (int i = 0; i < dims.nbDims; ++i) {
    if (dims.d[i] <= 0) {
      return true;
    }
  }
  return false;
}

DType ToDType(nvinfer1::DataType dtype, const std::string& tensor_name) {
  switch (dtype) {
    case nvinfer1::DataType::kFLOAT:
      return DType::kF32;
    case nvinfer1::DataType::kHALF:
      return DType::kF16;
    case nvinfer1::DataType::kINT8:
      return DType::kI8;
    case nvinfer1::DataType::kINT32:
      return DType::kI32;
    case nvinfer1::DataType::kINT64:
      return DType::kI64;
    case nvinfer1::DataType::kBOOL:
      return DType::kBool;
    default:
      break;
  }
  throw std::runtime_error("ModelDeployImpTensorRT: unsupported dtype of io tensor " + tensor_name);
}

void CheckInput(const TensorInfo& info, const TensorView& view, const std::string& context) {
  const std::string prefix = "ModelDeployImpTensorRT::" + context + ": input \"" + info.name + "\"";
  if (view.data == nullptr) {
    throw std::runtime_error(prefix + " has null data");
  }
  if (view.dtype != info.dtype) {
    throw std::runtime_error(prefix + " dtype mismatch: expect " + ToString(info.dtype) + ", got " +
                             ToString(view.dtype));
  }
  if (view.shape != info.shape) {
    throw std::runtime_error(prefix + " shape mismatch: expect " + ToString(info.shape) + ", got " +
                             ToString(view.shape));
  }
}

nvinfer1::Dims ResolveDims(const nvinfer1::Dims& onnx_dims, const std::vector<int64_t>& shape,
                           const std::string& input_name) {
  if (shape.size() != static_cast<size_t>(std::max(onnx_dims.nbDims, 0))) {
    throw std::runtime_error("ModelDeployImpTensorRT::LoadModel: input " + input_name + " has " +
                             std::to_string(onnx_dims.nbDims) + " dims, got shape " +
                             ToString(shape));
  }
  nvinfer1::Dims dims = onnx_dims;
  for (int32_t d = 0; d < onnx_dims.nbDims; ++d) {
    if (shape[d] < 1) {
      throw std::runtime_error("ModelDeployImpTensorRT::LoadModel: dim " + std::to_string(d) +
                               " of input " + input_name + " must be >= 1, got " +
                               std::to_string(shape[d]));
    }
    if (onnx_dims.d[d] >= 1 && onnx_dims.d[d] != shape[d]) {
      throw std::runtime_error("ModelDeployImpTensorRT::LoadModel: dim " + std::to_string(d) +
                               " of input " + input_name + " is fixed to " +
                               std::to_string(onnx_dims.d[d]) + " by the onnx file, got " +
                               std::to_string(shape[d]));
    }
    dims.d[d] = static_cast<int32_t>(shape[d]);
  }
  return dims;
}

nvinfer1::IOptimizationProfile* MakeFixedProfile(
    nvinfer1::IBuilder& builder, const nvinfer1::INetworkDefinition& network,
    const std::vector<std::vector<int64_t>>& input_shapes) {
  nvinfer1::IOptimizationProfile* profile = builder.createOptimizationProfile();
  if (!profile) {
    throw std::runtime_error(
        "ModelDeployImpTensorRT::LoadModel: Failed to create TensorRT optimization profile");
  }
  const int32_t input_count = network.getNbInputs();
  if (!input_shapes.empty() && static_cast<int32_t>(input_shapes.size()) != input_count) {
    throw std::runtime_error("ModelDeployImpTensorRT::LoadModel: input_shapes has " +
                             std::to_string(input_shapes.size()) + " entries but the model has " +
                             std::to_string(input_count) + " inputs");
  }
  for (int32_t i = 0; i < input_count; ++i) {
    const nvinfer1::ITensor* input = network.getInput(i);
    const std::string input_name = input->getName();
    const nvinfer1::Dims onnx_dims = input->getDimensions();
    nvinfer1::Dims dims = onnx_dims;
    if (!input_shapes.empty()) {
      dims = ResolveDims(onnx_dims, input_shapes[i], input_name);
    }
    if (HasDynamicDim(dims)) {
      throw std::runtime_error("ModelDeployImpTensorRT::LoadModel: dynamic input " + input_name +
                               " " + Describe(dims) + " needs input_shapes, e.g. LoadModel(path, " +
                               "{{1, 3, 224, 224}})");
    }
    if (!profile->setDimensions(input_name.c_str(), nvinfer1::OptProfileSelector::kMIN, dims) ||
        !profile->setDimensions(input_name.c_str(), nvinfer1::OptProfileSelector::kOPT, dims) ||
        !profile->setDimensions(input_name.c_str(), nvinfer1::OptProfileSelector::kMAX, dims)) {
      throw std::runtime_error(
          "ModelDeployImpTensorRT::LoadModel: Failed to set profile of input " + input_name);
    }
  }
  return profile;
}

std::string DescribeDevice(int device_id) {
  cudaDeviceProp props{};
  CVMODELDEPLOY_CUDA_CHECK(cudaGetDeviceProperties(&props, device_id));
  const std::string name = props.name;
  std::string clean;
  for (char c : name) {
    clean += std::isalnum(static_cast<unsigned char>(c)) != 0 ? c : '_';
  }
  return "sm" + std::to_string(props.major) + std::to_string(props.minor) + "." + clean;
}

std::string TensorrtVersion() {
  return std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR) + "." +
         std::to_string(NV_TENSORRT_PATCH);
}

EngineCacheKey MakeCacheKey(const std::string& model_path,
                            const std::vector<std::vector<int64_t>>& input_shapes,
                            const EngineOptions& options, int device_id) {
  const std::filesystem::path path(model_path);
  EngineCacheKey key;
  key.model_stem = path.stem().string();
  key.onnx_hash = Sha256FileHex(path);
  key.precision = options.precision;
  key.shapes = input_shapes;
  key.device = DescribeDevice(device_id);
  key.tensorrt_version = TensorrtVersion();
  key.opt_level = options.builder_opt_level;
  return key;
}

}

void ModelDeployImpTensorRT::LoadModel(const std::string& model_path,
                                       const std::vector<std::vector<int64_t>>& input_shapes,
                                       const EngineOptions& options,
                                       const RuntimeOptions& runtime) {
  const Precision precision = options.precision;
  if (precision != Precision::kFP32 && precision != Precision::kFP16) {
    throw std::invalid_argument("ModelDeployImpTensorRT::LoadModel: unsupported precision " +
                                std::to_string(static_cast<int>(precision)));
  }
  if (options.builder_opt_level < kMinBuilderOptimizationLevel ||
      options.builder_opt_level > kMaxBuilderOptimizationLevel) {
    throw std::invalid_argument(
        "ModelDeployImpTensorRT::LoadModel: unsupported builder optimization level " +
        std::to_string(options.builder_opt_level));
  }
  if (m_engine) {
    return;
  }
  CVMODELDEPLOY_CUDA_CHECK(cudaGetDevice(&m_device_id));
  CreateRuntime();

  std::optional<EngineCache> cache;
  if (options.engine_cache.enabled) {
    const std::filesystem::path model_dir = std::filesystem::path(model_path).parent_path();
    cache.emplace(options.engine_cache,
                  MakeCacheKey(model_path, input_shapes, options, m_device_id),
                  model_dir.empty() ? std::filesystem::path(".") : model_dir);
    std::vector<std::byte> bytes;
    std::filesystem::path source;
    if (cache->Load(bytes, source)) {
      if (SetEngineFromBytes(bytes, "LoadModel: engine cache " + source.string())) {
        m_loaded_from_cache = true;
        if (runtime.cuda_graph) {
          CaptureCudaGraph();
        }
        return;
      }
      std::cout << "[ModelDeployImpTensorRT] engine cache " << source
                << " cannot be deserialized, rebuilding" << std::endl;
    }
  }

  std::unique_ptr<nvinfer1::IBuilder> builder{nvinfer1::createInferBuilder(*m_logger)};
  if (!builder) {
    throw std::runtime_error(
        "ModelDeployImpTensorRT::LoadModel: Failed to create TensorRT builder");
  }

  const size_t flags =
      precision == Precision::kFP32
          ? 1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kSTRONGLY_TYPED)
          : 0;
  std::unique_ptr<nvinfer1::INetworkDefinition> network{builder->createNetworkV2(flags)};
  if (!network) {
    throw std::runtime_error(
        "ModelDeployImpTensorRT::LoadModel: Failed to create TensorRT network definition");
  }

  std::unique_ptr<nvonnxparser::IParser> parser{nvonnxparser::createParser(*network, *m_logger)};
  if (!parser->parseFromFile(model_path.c_str(),
                             static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
    throw std::runtime_error("ModelDeployImpTensorRT::LoadModel: Failed to parse ONNX file: " +
                             model_path);
  }

  std::unique_ptr<nvinfer1::IBuilderConfig> config{builder->createBuilderConfig()};
  if (!config) {
    throw std::runtime_error(
        "ModelDeployImpTensorRT::LoadModel: Failed to create TensorRT builder config");
  }
  config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, kWorkspaceBytes);
  config->setBuilderOptimizationLevel(options.builder_opt_level);
  if (precision == Precision::kFP16) {
// Deprecated in TRT 10.12 in favour of strongly typed FP16 ONNX files, but still the only way
// to let the builder pick FP16 tactics for an FP32 ONNX while keeping FP32 io tensors.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    config->setFlag(nvinfer1::BuilderFlag::kFP16);
#pragma GCC diagnostic pop
  }
  nvinfer1::IOptimizationProfile* profile = MakeFixedProfile(*builder, *network, input_shapes);
  if (config->addOptimizationProfile(profile) < 0) {
    throw std::runtime_error("ModelDeployImpTensorRT::LoadModel: Failed to add profile");
  }

  std::unique_ptr<nvinfer1::IHostMemory> serialized{
      builder->buildSerializedNetwork(*network, *config)};
  if (!serialized) {
    throw std::runtime_error(
        "ModelDeployImpTensorRT::LoadModel: Failed to build serialized network");
  }

  std::shared_ptr<nvinfer1::ICudaEngine> engine{
      m_runtime->deserializeCudaEngine(serialized->data(), serialized->size())};
  SetEngine(std::move(engine), "LoadModel: " + model_path + " [" + ToString(precision) + "]");
  if (runtime.cuda_graph) {
    CaptureCudaGraph();
  }
  if (cache) {
    const std::filesystem::path stored = cache->Store(serialized->data(), serialized->size());
    if (!stored.empty()) {
      std::cout << "[ModelDeployImpTensorRT] engine cached: " << stored << std::endl;
    }
  }
}

bool ModelDeployImpTensorRT::SetEngineFromBytes(const std::vector<std::byte>& bytes,
                                                const std::string& context) {
  std::shared_ptr<nvinfer1::ICudaEngine> engine{
      m_runtime->deserializeCudaEngine(bytes.data(), bytes.size())};
  if (!engine) {
    return false;
  }
  try {
    SetEngine(std::move(engine), context);
  } catch (const std::exception& e) {
    std::cout << "[ModelDeployImpTensorRT] " << context << ": " << e.what() << ", rebuilding"
              << std::endl;
    return false;
  }
  return true;
}

std::vector<TensorInfo> ModelDeployImpTensorRT::InputInfos() const {
  RequireLoaded("InputInfos");
  std::vector<TensorInfo> infos;
  infos.reserve(m_inputs.size());
  for (const Binding& binding : m_inputs) {
    infos.push_back(binding.info);
  }
  return infos;
}

std::vector<TensorInfo> ModelDeployImpTensorRT::OutputInfos() const {
  RequireLoaded("OutputInfos");
  std::vector<TensorInfo> infos;
  infos.reserve(m_outputs.size());
  for (const Binding& binding : m_outputs) {
    infos.push_back(binding.info);
  }
  return infos;
}

ModelDeployImpTensorRT::~ModelDeployImpTensorRT() {
  if (m_graph_exec) {
    cudaGraphExecDestroy(m_graph_exec);
  }
  ReleaseBindings(m_inputs);
  ReleaseBindings(m_outputs);
  if (m_stream) {
    cudaStreamDestroy(m_stream);
  }
}

void ModelDeployImpTensorRT::CreateRuntime() {
  m_runtime.reset(nvinfer1::createInferRuntime(*m_logger));
  if (!m_runtime) {
    throw std::runtime_error("ModelDeployImpTensorRT: Failed to create TensorRT runtime");
  }
}

void ModelDeployImpTensorRT::SetEngine(std::shared_ptr<nvinfer1::ICudaEngine> engine,
                                       const std::string& context) {
  if (!engine) {
    throw std::runtime_error("ModelDeployImpTensorRT::" + context +
                             ": Failed to deserialize CUDA engine");
  }
  InitInferenceResources(*engine);
  m_engine = std::move(engine);
  for (const Binding& binding : m_inputs) {
    std::cout << "[ModelDeployImpTensorRT] " << context << ": input \"" << binding.info.name
              << "\" " << ToString(binding.info.dtype) << " " << ToString(binding.info.shape)
              << std::endl;
  }
  for (const Binding& binding : m_outputs) {
    std::cout << "[ModelDeployImpTensorRT] " << context << ": output \"" << binding.info.name
              << "\" " << ToString(binding.info.dtype) << " " << ToString(binding.info.shape)
              << std::endl;
  }
  Warmup();
}

void ModelDeployImpTensorRT::InitInferenceResources(nvinfer1::ICudaEngine& engine) {
  std::unique_ptr<nvinfer1::IExecutionContext> context{engine.createExecutionContext()};
  if (!context) {
    throw std::runtime_error("ModelDeployImpTensorRT: Failed to create execution context");
  }

  std::vector<Binding> inputs;
  std::vector<Binding> outputs;
  try {
    const int32_t tensor_count = engine.getNbIOTensors();
    for (int32_t i = 0; i < tensor_count; ++i) {
      const char* tensor_name = engine.getIOTensorName(i);
      if (tensor_name == nullptr) {
        throw std::runtime_error("ModelDeployImpTensorRT: Failed to get io tensor " +
                                 std::to_string(i));
      }
      Binding binding;
      binding.info.name = tensor_name;
      binding.info.dtype = ToDType(engine.getTensorDataType(tensor_name), binding.info.name);
      const nvinfer1::Dims dims = context->getTensorShape(tensor_name);
      if (HasDynamicDim(dims)) {
        throw std::runtime_error("ModelDeployImpTensorRT: dynamic shape is not supported: " +
                                 binding.info.name + " " + Describe(dims));
      }
      binding.info.shape.assign(dims.d, dims.d + dims.nbDims);
      binding.count = NumElements(binding.info.shape);
      const size_t bytes = binding.count * SizeOf(binding.info.dtype);
      const bool is_input = engine.getTensorIOMode(tensor_name) == nvinfer1::TensorIOMode::kINPUT;
      std::vector<Binding>& side = is_input ? inputs : outputs;
      side.push_back(std::move(binding));
      CVMODELDEPLOY_CUDA_CHECK(cudaMalloc(&side.back().device, bytes));
      CVMODELDEPLOY_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&side.back().host), bytes));
      if (!context->setTensorAddress(tensor_name, side.back().device)) {
        throw std::runtime_error("ModelDeployImpTensorRT: Failed to bind device buffer of " +
                                 side.back().info.name);
      }
    }
    CVMODELDEPLOY_CUDA_CHECK(cudaStreamCreate(&m_stream));
  } catch (...) {
    ReleaseBindings(inputs);
    ReleaseBindings(outputs);
    throw;
  }
  m_context = std::move(context);
  m_inputs = std::move(inputs);
  m_outputs = std::move(outputs);
}

void ModelDeployImpTensorRT::ReleaseBindings(std::vector<Binding>& bindings) {
  for (Binding& binding : bindings) {
    if (binding.device) {
      cudaFree(binding.device);
    }
    if (binding.host) {
      cudaFreeHost(binding.host);
    }
  }
  bindings.clear();
}

void ModelDeployImpTensorRT::RequireLoaded(const std::string& context) const {
  if (!m_engine || !m_context) {
    throw std::runtime_error("ModelDeployImpTensorRT::" + context + ": engine is not built yet");
  }
}

void ModelDeployImpTensorRT::Warmup() {
  std::vector<TensorView> inputs;
  inputs.reserve(m_inputs.size());
  for (const Binding& binding : m_inputs) {
    std::memset(binding.host, 0, binding.count * SizeOf(binding.info.dtype));
    inputs.push_back({binding.info.dtype, binding.info.shape, binding.host});
  }

  const auto start_time = std::chrono::steady_clock::now();
  for (int i = 0; i < kWarmupRuns; ++i) {
    (void)InferViews(inputs);
  }
  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_time)
          .count();
  std::cout << "[ModelDeployImpTensorRT] warmup: " << kWarmupRuns << " runs in " << elapsed_ms
            << " ms" << std::endl;
}

void ModelDeployImpTensorRT::Enqueue(std::vector<TensorView>& inputs, const std::string& context) {
  RequireLoaded(context);
  int current_device_id = 0;
  CVMODELDEPLOY_CUDA_CHECK(cudaGetDevice(&current_device_id));
  if (current_device_id != m_device_id) {
    throw std::runtime_error("ModelDeployImpTensorRT::" + context + ": GPU id mismatch: expect " +
                             std::to_string(m_device_id) + ", current " +
                             std::to_string(current_device_id));
  }
  if (inputs.size() != m_inputs.size()) {
    throw std::runtime_error("ModelDeployImpTensorRT::" + context +
                             ": input count mismatch: expect " + std::to_string(m_inputs.size()) +
                             ", got " + std::to_string(inputs.size()));
  }
  for (size_t i = 0; i < m_inputs.size(); ++i) {
    CheckInput(m_inputs[i].info, inputs[i], context);
  }

  for (size_t i = 0; i < m_inputs.size(); ++i) {
    const Binding& binding = m_inputs[i];
    const size_t bytes = binding.count * SizeOf(binding.info.dtype);
    if (inputs[i].on_device) {
      if (inputs[i].data != binding.device) {
        CVMODELDEPLOY_CUDA_CHECK(cudaMemcpyAsync(binding.device, inputs[i].data, bytes,
                                                 cudaMemcpyDeviceToDevice, m_stream));
      }
      continue;
    }
    if (inputs[i].data != binding.host) {
      std::memcpy(binding.host, inputs[i].data, bytes);
    }
    CVMODELDEPLOY_CUDA_CHECK(
        cudaMemcpyAsync(binding.device, binding.host, bytes, cudaMemcpyHostToDevice, m_stream));
  }
  if (m_graph_exec) {
    CVMODELDEPLOY_CUDA_CHECK(cudaGraphLaunch(m_graph_exec, m_stream));
  } else {
    SubmitInference();
  }
  CVMODELDEPLOY_CUDA_CHECK(cudaStreamSynchronize(m_stream));
}

void ModelDeployImpTensorRT::SubmitInference() {
  if (!m_context->enqueueV3(m_stream)) {
    throw std::runtime_error("ModelDeployImpTensorRT: enqueueV3 failed");
  }
  for (const Binding& binding : m_outputs) {
    const size_t bytes = binding.count * SizeOf(binding.info.dtype);
    CVMODELDEPLOY_CUDA_CHECK(
        cudaMemcpyAsync(binding.host, binding.device, bytes, cudaMemcpyDeviceToHost, m_stream));
  }
}

cudaStream_t ModelDeployImpTensorRT::Stream() const {
  RequireLoaded("Stream");
  return m_stream;
}

TensorView ModelDeployImpTensorRT::DeviceInputView(size_t index) const {
  RequireLoaded("DeviceInputView");
  if (index >= m_inputs.size()) {
    throw std::out_of_range("ModelDeployImpTensorRT::DeviceInputView: input index " +
                            std::to_string(index) + " is out of range, the model has " +
                            std::to_string(m_inputs.size()) + " input(s)");
  }
  const Binding& binding = m_inputs[index];
  return {binding.info.dtype, binding.info.shape, binding.device, true};
}

bool ModelDeployImpTensorRT::CaptureCudaGraph() {
  const cudaError_t begin = cudaStreamBeginCapture(m_stream, cudaStreamCaptureModeThreadLocal);
  if (begin != cudaSuccess) {
    (void)cudaGetLastError();
    std::cout << "[ModelDeployImpTensorRT] CUDA graph capture failed (" << cudaGetErrorString(begin)
              << "), using enqueueV3" << std::endl;
    return false;
  }
  bool captured = true;
  std::string reason;
  try {
    SubmitInference();
  } catch (const std::exception& e) {
    captured = false;
    reason = e.what();
  }
  cudaGraph_t graph = nullptr;
  const cudaError_t end = cudaStreamEndCapture(m_stream, &graph);
  if (!captured || end != cudaSuccess) {
    if (graph != nullptr) {
      cudaGraphDestroy(graph);
    }
    (void)cudaGetLastError();
    std::cout << "[ModelDeployImpTensorRT] CUDA graph capture failed ("
              << (captured ? cudaGetErrorString(end) : reason) << "), using enqueueV3" << std::endl;
    return false;
  }
  cudaGraphExec_t exec = nullptr;
  CVMODELDEPLOY_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
  cudaGraphDestroy(graph);
  m_graph_exec = exec;
  std::cout << "[ModelDeployImpTensorRT] inference runs as a captured CUDA graph" << std::endl;
  return true;
}

std::vector<Tensor> ModelDeployImpTensorRT::Inference(std::vector<TensorView> inputs) {
  Enqueue(inputs, "Inference");
  std::vector<Tensor> outputs;
  outputs.reserve(m_outputs.size());
  for (const Binding& binding : m_outputs) {
    Tensor tensor;
    tensor.dtype = binding.info.dtype;
    tensor.shape = binding.info.shape;
    tensor.data.assign(binding.host, binding.host + binding.count * SizeOf(binding.info.dtype));
    outputs.push_back(std::move(tensor));
  }
  return outputs;
}

std::vector<TensorView> ModelDeployImpTensorRT::InferViews(std::vector<TensorView> inputs) {
  Enqueue(inputs, "InferViews");
  std::vector<TensorView> views;
  views.reserve(m_outputs.size());
  for (const Binding& binding : m_outputs) {
    views.push_back({binding.info.dtype, binding.info.shape, binding.host});
  }
  return views;
}

}
