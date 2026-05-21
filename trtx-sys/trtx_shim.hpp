/*
 * trtx_shim.hpp - flat C wrapper over TensorRT-RTX C++ API.
 *
 * This header is processed by bindgen, so it must stay pure C: only <stddef.h>
 * and <stdint.h> includes, only plain C types and opaque struct forward
 * declarations. The corresponding implementation in trtx_shim.cpp includes the
 * real TensorRT headers and reinterpret_cast's the opaque pointers to the
 * matching nvinfer1::I* type.
 *
 * Naming convention: trtx_<class_snake>_<method_snake>. The first argument is
 * always the opaque object pointer (const-qualified for getters).
 *
 * Lifecycle: TensorRT objects returned by factory functions are owned by the
 * caller. trtx_<class>_destroy must be called exactly once per returned
 * pointer (it invokes the C++ virtual destructor).
 */

#ifndef TRTX_SHIM_H
#define TRTX_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Opaque types - one per nvinfer1::I* / nvonnxparser::I* class we expose.
 *
 * Reinterpret-cast layout: TrtxFoo* is bit-identical to nvinfer1::IFoo*.
 * Classes are added here as they migrate off autocxx.
 * ============================================================================ */

typedef struct TrtxHostMemory TrtxHostMemory;

/* ============================================================================
 * IHostMemory - https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_host_memory.html
 * ============================================================================ */

/* IHostMemory::data() - pointer to the buffer. Valid until destroy. */
void const *trtx_host_memory_data(TrtxHostMemory const *mem);

/* IHostMemory::size() - buffer length in bytes. */
size_t trtx_host_memory_size(TrtxHostMemory const *mem);

/* IHostMemory::type() - returns nvinfer1::DataType as int32_t. */
int32_t trtx_host_memory_type(TrtxHostMemory const *mem);

/* Releases the buffer (virtual destructor). Pointer is invalid after this. */
void trtx_host_memory_destroy(TrtxHostMemory *mem);

#ifdef __cplusplus
}
#endif

#endif /* TRTX_SHIM_H */
