/*
 * trtx_shim.cpp - implementation of the flat C wrapper over TensorRT-RTX.
 *
 * Each function in here is a thin forwarder: reinterpret_cast the opaque
 * pointer to the matching nvinfer1::I* type and call the real method. Method
 * forwarders go through the C++ vtable, so they work in both link-time and
 * dlopen modes. Free factory functions (createInferBuilder etc.) require
 * link-time symbol resolution and live behind TRTX_LINK_TENSORRT_RTX.
 */

#include "trtx_shim.hpp"

#include <NvInfer.h>
#include <NvInferRuntime.h>

namespace {

inline nvinfer1::IHostMemory *as_host_memory(TrtxHostMemory *p) {
    return reinterpret_cast<nvinfer1::IHostMemory *>(p);
}

inline nvinfer1::IHostMemory const *as_host_memory(TrtxHostMemory const *p) {
    return reinterpret_cast<nvinfer1::IHostMemory const *>(p);
}

} // namespace

extern "C" {

void const *trtx_host_memory_data(TrtxHostMemory const *mem) {
    return mem ? as_host_memory(mem)->data() : nullptr;
}

size_t trtx_host_memory_size(TrtxHostMemory const *mem) {
    return mem ? as_host_memory(mem)->size() : 0;
}

int32_t trtx_host_memory_type(TrtxHostMemory const *mem) {
    return mem ? static_cast<int32_t>(as_host_memory(mem)->type()) : 0;
}

void trtx_host_memory_destroy(TrtxHostMemory *mem) {
    delete as_host_memory(mem);
}

} // extern "C"
