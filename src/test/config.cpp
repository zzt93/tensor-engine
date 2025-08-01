#include "../../include/config.h"

const int length_m = 5;
const int length_n = 4;
const int length_k = 4;

const bool g_testing = true;
#ifdef USE_CUDA
const tensorengine::DeviceType g_device = tensorengine::DeviceType::CUDA;

#else
const tensorengine::DeviceType g_device = tensorengine::DeviceType::CPU;
#endif

const std::string g_logfile = "run.log";

const std::map<std::string, std::vector<int>> g_dims = {
        {"input", {length_m, length_k}},
        {"mm_weight", {length_k, length_n}},
        {"bias", {length_m, length_n}},
};
