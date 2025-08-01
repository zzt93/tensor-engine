#pragma once

#include "enum.h"
#include "iostream"
#include "vector"
#include <map>
#include "cutlass.h"

extern const bool g_testing;
extern const tensorengine::DeviceType g_device;
extern const std::string g_logfile;
extern const std::map<std::string, std::vector<int>> g_dims;