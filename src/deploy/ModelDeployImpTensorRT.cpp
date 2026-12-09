#include "deploy/ModelDeployImpTensorRT.h"

#include <cctype>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

#include "NvInfer.h"
#include "NvOnnxParser.h"

#include "common/CudaCheck.h"
#include "common/CommonDefine.h"

namespace deploy {

namespace {

std::string GetGpuTag() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    return "gpu_unknown";
  }
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
    return "gpu_unknown";
  }
  std::string name = prop.name;
  for (char& c : name) {
    if (!std::isalnum(static_cast<unsigned char>(c))) {
      c = '_';
    }
  }
  return name + "_sm" + std::to_string(prop.major) + std::to_string(prop.minor);
}

std::string MakeEngineFilePath(const std::string& model_path) {
  size_t dot_pos = model_path.find_last_of('.');
  std::string base = (dot_pos == std::string::npos) ? model_path : model_path.substr(0, dot_pos);
  return base + "." + GetGpuTag() + ".trt" + std::to_string(NV_TENSORRT_MAJOR) + "." +
         std::to_string(NV_TENSORRT_MINOR) + ".engine";
}

}

void ModelDeployImpTensorRT::Init(const DeploySettings& settings) {
  if (settings.platform != Platform::kGpu) {
    throw std::invalid_argument("ModelDeployImpTensorRT::Init: only Platform::kGpu is supported");
  }
  int device_count = 0;
  LLMDEPLOY_CUDA_CHECK(cudaGetDeviceCount(&device_count));
  if (settings.device_id < 0 || settings.device_id >= device_count) {
    throw std::invalid_argument("ModelDeployImpTensorRT::Init: device_id " +
                                std::to_string(settings.device_id) +
                                " out of range, device count " + std::to_string(device_count));
  }
  m_device_id = settings.device_id;
}

void ModelDeployImpTensorRT::LoadModel(const std::string& model_path) {
  if (m_is_engine_built) {
    return;
  }
  if (m_device_id < 0) {
    throw std::logic_error("ModelDeployImpTensorRT::LoadModel: call Init first");
  }
  LLMDEPLOY_CUDA_CHECK(cudaSetDevice(m_device_id));
  m_runtime.reset(nvinfer1::createInferRuntime(*m_logger));
  if (!m_runtime) {
    throw std::runtime_error(
        "ModelDeployImpTensorRT::LoadModel: Failed to create TensorRT runtime");
  }

  std::string engine_path = MakeEngineFilePath(model_path);
  std::ifstream fin(engine_path, std::ios::binary);
  if (fin) {
    fin.seekg(0, std::ios::end);
    const std::streamsize file_size = static_cast<std::streamsize>(fin.tellg());
    fin.seekg(0, std::ios::beg);
    m_engine_file.resize(static_cast<size_t>(file_size));
    fin.read(m_engine_file.data(), file_size);
    m_engine.reset(m_runtime->deserializeCudaEngine(m_engine_file.data(), m_engine_file.size()));
    m_engine_file.clear();
    m_engine_file.shrink_to_fit();
    if (m_engine) {
      std::cout << "[ModelDeployImpTensorRT] loaded engine from cache: " << engine_path
                << std::endl;
      if (!InitInferenceResources()) {
        throw std::runtime_error(
            "ModelDeployImpTensorRT::LoadModel: Failed to init inference resources");
      }
      m_is_engine_built = true;
      Warmup();
      return;
    }
    std::cout << "[ModelDeployImpTensorRT] engine cache invalid, rebuilding: " << engine_path
              << std::endl;
    m_engine_file.clear();
    m_engine.reset();
  }

  std::unique_ptr<nvinfer1::IBuilder> builder{nvinfer1::createInferBuilder(*m_logger)};
  if (!builder) {
    throw std::runtime_error(
        "ModelDeployImpTensorRT::LoadModel: Failed to create TensorRT builder");
  }

  size_t flags =
      1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kSTRONGLY_TYPED);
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
  const long long kOneGB = 1LL << 30;
  config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, kOneGB);

  nvinfer1::IOptimizationProfile* profile = builder->createOptimizationProfile();
  if (!profile) {
    throw std::runtime_error(
        "ModelDeployImpTensorRT::LoadModel: Failed to create TensorRT optimization profile");
  }
  const nvinfer1::Dims fixed_dims{4, {1, kChannelNum, kTargetH, kTargetW}};
  profile->setDimensions(network->getInput(0)->getName(), nvinfer1::OptProfileSelector::kMIN,
                         fixed_dims);
  profile->setDimensions(network->getInput(0)->getName(), nvinfer1::OptProfileSelector::kOPT,
                         fixed_dims);
  profile->setDimensions(network->getInput(0)->getName(), nvinfer1::OptProfileSelector::kMAX,
                         fixed_dims);
  config->addOptimizationProfile(profile);

  std::unique_ptr<nvinfer1::IHostMemory> serialized{
      builder->buildSerializedNetwork(*network, *config)};
  if (!serialized) {
    throw std::runtime_error(
        "ModelDeployImpTensorRT::LoadModel: Failed to build serialized network");
  }
  m_engine_file.assign(static_cast<const char*>(serialized->data()),
                       static_cast<const char*>(serialized->data()) + serialized->size());

  std::ofstream fout(engine_path, std::ios::binary);
  if (fout &&
      fout.write(m_engine_file.data(), static_cast<std::streamsize>(m_engine_file.size()))) {
    std::cout << "[ModelDeployImpTensorRT] engine saved to: " << engine_path << std::endl;
  } else {
    std::cout << "[ModelDeployImpTensorRT] warning: failed to write engine file: " << engine_path
              << std::endl;
  }

  m_engine.reset(m_runtime->deserializeCudaEngine(m_engine_file.data(), m_engine_file.size()));
  m_engine_file.clear();
  m_engine_file.shrink_to_fit();
  if (!InitInferenceResources()) {
    throw std::runtime_error(
        "ModelDeployImpTensorRT::LoadModel: Failed to init inference resources");
  }
  m_is_engine_built = true;
  Warmup();
}

ModelDeployImpTensorRT::~ModelDeployImpTensorRT() {
  if (m_p_input) {
    cudaFreeHost(m_p_input);
  }
  if (m_p_output) {
    cudaFreeHost(m_p_output);
  }
  if (m_d_input) {
    cudaFree(m_d_input);
  }
  if (m_d_output) {
    cudaFree(m_d_output);
  }
  if (m_stream) {
    cudaStreamDestroy(m_stream);
  }
}

bool ModelDeployImpTensorRT::InitInferenceResources() {
  m_context.reset(m_engine->createExecutionContext());
  if (!m_context) {
    return false;
  }

  char const* const input_name = m_engine->getIOTensorName(0);
  char const* const output_name = m_engine->getIOTensorName(1);
  const nvinfer1::Dims input_dims = m_context->getTensorShape(input_name);
  const nvinfer1::Dims output_dims = m_context->getTensorShape(output_name);
  if (input_dims.nbDims <= 0 || output_dims.nbDims <= 0) {
    return false;
  }
  m_input_count = 1;
  for (int32_t i = 0; i < input_dims.nbDims; ++i) {
    m_input_count *= input_dims.d[i];
  }
  m_output_count = 1;
  for (int32_t i = 0; i < output_dims.nbDims; ++i) {
    m_output_count *= output_dims.d[i];
  }

  if (cudaStreamCreate(&m_stream) != cudaSuccess) {
    return false;
  }
  if (cudaMalloc(&m_d_input, m_input_count * sizeof(float)) != cudaSuccess) {
    return false;
  }
  if (cudaMalloc(&m_d_output, m_output_count * sizeof(float)) != cudaSuccess) {
    return false;
  }
  if (cudaMallocHost(reinterpret_cast<void**>(&m_p_input), m_input_count * sizeof(float)) !=
      cudaSuccess) {
    return false;
  }
  if (cudaMallocHost(reinterpret_cast<void**>(&m_p_output), m_output_count * sizeof(float)) !=
      cudaSuccess) {
    return false;
  }

  if (!m_context->setTensorAddress(input_name, m_d_input) ||
      !m_context->setTensorAddress(output_name, m_d_output)) {
    return false;
  }
  return true;
}

void ModelDeployImpTensorRT::Warmup() {
  const std::vector<float> warmup_input(m_input_count, 0.0f);

  const auto start_time = std::chrono::steady_clock::now();
  for (int i = 0; i < kWarmupRuns; ++i) {
    Inference(warmup_input);
  }
  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_time)
          .count();
  std::cout << "[ModelDeployImpTensorRT] warmup: " << kWarmupRuns << " runs in " << elapsed_ms
            << " ms" << std::endl;
}

std::vector<float> ModelDeployImpTensorRT::Inference(const std::vector<float>& input_image) {
  if (!m_is_engine_built || !m_context) {
    throw std::runtime_error("ModelDeployImpTensorRT::Inference: engine is not built yet");
  }
  int current_device_id = 0;
  LLMDEPLOY_CUDA_CHECK(cudaGetDevice(&current_device_id));
  if (current_device_id != m_device_id) {
    throw std::runtime_error("ModelDeployImpTensorRT::Inference: GPU id mismatch: expect " +
                             std::to_string(m_device_id) + ", current " +
                             std::to_string(current_device_id));
  }
  if (input_image.size() != m_input_count) {
    throw std::runtime_error("ModelDeployImpTensorRT::Inference: input size mismatch: expect " +
                             std::to_string(m_input_count));
  }

  std::copy(input_image.begin(), input_image.end(), m_p_input);
  LLMDEPLOY_CUDA_CHECK(cudaMemcpyAsync(m_d_input, m_p_input, m_input_count * sizeof(float),
                                       cudaMemcpyHostToDevice, m_stream));

  if (!m_context->enqueueV3(m_stream)) {
    throw std::runtime_error("ModelDeployImpTensorRT::Inference: enqueueV3 failed");
  }

  LLMDEPLOY_CUDA_CHECK(cudaMemcpyAsync(m_p_output, m_d_output, m_output_count * sizeof(float),
                                       cudaMemcpyDeviceToHost, m_stream));
  LLMDEPLOY_CUDA_CHECK(cudaStreamSynchronize(m_stream));
  return std::vector<float>(m_p_output, m_p_output + m_output_count);
}

}
