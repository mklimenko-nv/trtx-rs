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
typedef struct TrtxEngineInspector TrtxEngineInspector;
typedef struct TrtxSerializationConfig TrtxSerializationConfig;
typedef struct TrtxOptimizationProfile TrtxOptimizationProfile;
typedef struct TrtxTensor TrtxTensor;
/* TrtxLayer is the universal opaque pointer for every nvinfer1::I*Layer. The
 * concrete C++ type is encoded in the function name (trtx_<class>_<method>).
 * Cross-layer methods (setName, getInput, getNbInputs, ...) live under
 * trtx_layer_* and apply to all subclasses. */
typedef struct TrtxLayer TrtxLayer;

/* Special TRT constructs that are not ILayer subclasses (own opaque types). */
typedef struct TrtxAttention TrtxAttention;
typedef struct TrtxLoop TrtxLoop;
typedef struct TrtxIfConditional TrtxIfConditional;
typedef struct TrtxNetworkDefinition TrtxNetworkDefinition;

/* Weights is a POD passed by value (mirrors nvinfer1::Weights). The .cpp has
 * a static_assert that the layouts match. */
typedef struct TrtxWeights {
    int32_t data_type; /* nvinfer1::DataType */
    void const *values;
    int64_t count;
} TrtxWeights;

/* Dims is a POD struct mirroring nvinfer1::Dims64 (compile-time checked in the
 * .cpp). Defined here instead of opaque so it can be passed by value. */
typedef struct TrtxDims {
    int32_t nb_dims;
    int64_t d[8];
} TrtxDims;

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

/* ============================================================================
 * IEngineInspector - https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_engine_inspector.html
 *
 * Lifetime: owned by the ICudaEngine that created it; do NOT destroy here.
 * `format` is nvinfer1::LayerInformationFormat as int32_t.
 * Returned char* lives until the next call on the same inspector.
 * ============================================================================ */

char const *trtx_engine_inspector_get_layer_information(
    TrtxEngineInspector *insp, int32_t layer_index, int32_t format);
char const *trtx_engine_inspector_get_engine_information(
    TrtxEngineInspector const *insp, int32_t format);
void trtx_engine_inspector_destroy(TrtxEngineInspector *insp);

/* ============================================================================
 * ISerializationConfig - https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_serialization_config.html
 *
 * `flag` is nvinfer1::SerializationFlag as int32_t (single bit position).
 * set/clear/setFlags return true on success.
 * ============================================================================ */

int32_t trtx_serialization_config_set_flag(TrtxSerializationConfig *cfg, int32_t flag);
int32_t trtx_serialization_config_clear_flag(TrtxSerializationConfig *cfg, int32_t flag);
int32_t trtx_serialization_config_get_flag(TrtxSerializationConfig const *cfg, int32_t flag);
int32_t trtx_serialization_config_set_flags(TrtxSerializationConfig *cfg, uint32_t flags);
uint32_t trtx_serialization_config_get_flags(TrtxSerializationConfig const *cfg);
void trtx_serialization_config_destroy(TrtxSerializationConfig *cfg);

/* ============================================================================
 * IOptimizationProfile - https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_optimization_profile.html
 *
 * Lifetime: owned by the IBuilder that created it; do NOT destroy here.
 * Selectors / flags are int32_t casts of nvinfer1::OptProfileSelector.
 * ============================================================================ */

int32_t trtx_optimization_profile_set_dimensions(
    TrtxOptimizationProfile *prof, char const *input_name, int32_t select,
    TrtxDims const *dims);
TrtxDims trtx_optimization_profile_get_dimensions(
    TrtxOptimizationProfile const *prof, char const *input_name, int32_t select);
int32_t trtx_optimization_profile_set_shape_values_v2(
    TrtxOptimizationProfile *prof, char const *input_name, int32_t select,
    int64_t const *values, int32_t nb_values);
int32_t trtx_optimization_profile_set_extra_memory_target(
    TrtxOptimizationProfile *prof, float target);
float trtx_optimization_profile_get_extra_memory_target(
    TrtxOptimizationProfile const *prof);
int32_t trtx_optimization_profile_is_valid(TrtxOptimizationProfile const *prof);

/* ============================================================================
 * ITensor - https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_tensor.html
 *
 * Lifetime: owned by the INetworkDefinition that created the tensor.
 * ============================================================================ */

char const *trtx_tensor_get_name(TrtxTensor const *t);
void trtx_tensor_set_name(TrtxTensor *t, char const *name);
void trtx_tensor_set_dimension_name(TrtxTensor *t, int32_t index, char const *name);
void trtx_tensor_set_dimensions(TrtxTensor *t, TrtxDims const *dims);
TrtxDims trtx_tensor_get_dimensions(TrtxTensor const *t);
int32_t trtx_tensor_get_type(TrtxTensor const *t);
int32_t trtx_tensor_is_execution_tensor(TrtxTensor const *t);
int32_t trtx_tensor_is_shape_tensor(TrtxTensor const *t);
int32_t trtx_tensor_is_network_input(TrtxTensor const *t);
int32_t trtx_tensor_is_network_output(TrtxTensor const *t);
void trtx_tensor_set_allowed_formats(TrtxTensor *t, uint32_t formats);

/* ============================================================================
 * ILayer base methods - applicable to every nvinfer1::I*Layer subclass.
 * https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_layer.html
 *
 * Lifetime: layers are owned by their parent INetworkDefinition; do NOT destroy.
 * getType returns nvinfer1::LayerType as int32_t.
 * ============================================================================ */

char const *trtx_layer_get_name(TrtxLayer const *l);
void trtx_layer_set_name(TrtxLayer *l, char const *name);
int32_t trtx_layer_get_type(TrtxLayer const *l);
int32_t trtx_layer_get_nb_inputs(TrtxLayer const *l);
int32_t trtx_layer_get_nb_outputs(TrtxLayer const *l);
TrtxTensor *trtx_layer_get_input(TrtxLayer const *l, int32_t index);
TrtxTensor *trtx_layer_get_output(TrtxLayer const *l, int32_t index);
void trtx_layer_set_input(TrtxLayer *l, int32_t index, TrtxTensor *tensor);
void trtx_layer_set_metadata(TrtxLayer *l, char const *metadata);
char const *trtx_layer_get_metadata(TrtxLayer const *l);

/* ============================================================================
 * Concrete layer methods. All take TrtxLayer* and the .cpp casts to the
 * concrete nvinfer1::I*Layer (single inheritance, so reinterpret_cast is fine).
 * Functions are grouped by class for readability.
 * ============================================================================ */

/* --- IShuffleLayer --- */
void trtx_shuffle_layer_set_reshape_dimensions(TrtxLayer *l, TrtxDims const *dims);
void trtx_shuffle_layer_set_first_transpose(TrtxLayer *l, int32_t const order[8]);
void trtx_shuffle_layer_set_second_transpose(TrtxLayer *l, int32_t const order[8]);

/* --- IResizeLayer --- */
void trtx_resize_layer_set_output_dimensions(TrtxLayer *l, TrtxDims const *dims);
TrtxDims trtx_resize_layer_get_output_dimensions(TrtxLayer const *l);
void trtx_resize_layer_set_scales(TrtxLayer *l, float const *scales, int32_t n);
int32_t trtx_resize_layer_get_scales(TrtxLayer const *l, int32_t size, float *out);
void trtx_resize_layer_set_resize_mode(TrtxLayer *l, int32_t mode);
int32_t trtx_resize_layer_get_resize_mode(TrtxLayer const *l);
void trtx_resize_layer_set_coordinate_transformation(TrtxLayer *l, int32_t mode);
int32_t trtx_resize_layer_get_coordinate_transformation(TrtxLayer const *l);
void trtx_resize_layer_set_selector_for_single_pixel(TrtxLayer *l, int32_t mode);
int32_t trtx_resize_layer_get_selector_for_single_pixel(TrtxLayer const *l);
void trtx_resize_layer_set_nearest_rounding(TrtxLayer *l, int32_t mode);
int32_t trtx_resize_layer_get_nearest_rounding(TrtxLayer const *l);
void trtx_resize_layer_set_cubic_coeff(TrtxLayer *l, float a);
float trtx_resize_layer_get_cubic_coeff(TrtxLayer const *l);
void trtx_resize_layer_set_exclude_outside(TrtxLayer *l, int32_t exclude);
int32_t trtx_resize_layer_get_exclude_outside(TrtxLayer const *l);

/* --- IGatherLayer --- */
void trtx_gather_layer_set_mode(TrtxLayer *l, int32_t mode);

/* --- IScatterLayer --- */
void trtx_scatter_layer_set_mode(TrtxLayer *l, int32_t mode);
void trtx_scatter_layer_set_axis(TrtxLayer *l, int32_t axis);

/* --- IConvolutionLayer --- */
void trtx_convolution_layer_set_stride_nd(TrtxLayer *l, TrtxDims const *stride);
void trtx_convolution_layer_set_padding_nd(TrtxLayer *l, TrtxDims const *padding);
void trtx_convolution_layer_set_dilation_nd(TrtxLayer *l, TrtxDims const *dilation);
void trtx_convolution_layer_set_nb_groups(TrtxLayer *l, int64_t num_groups);

/* --- IDeconvolutionLayer --- */
void trtx_deconvolution_layer_set_stride_nd(TrtxLayer *l, TrtxDims const *stride);
void trtx_deconvolution_layer_set_pre_padding(TrtxLayer *l, TrtxDims const *padding);
void trtx_deconvolution_layer_set_post_padding(TrtxLayer *l, TrtxDims const *padding);
void trtx_deconvolution_layer_set_dilation_nd(TrtxLayer *l, TrtxDims const *dilation);
void trtx_deconvolution_layer_set_nb_groups(TrtxLayer *l, int64_t num_groups);

/* --- IPoolingLayer --- */
void trtx_pooling_layer_set_pooling_type(TrtxLayer *l, int32_t pooling_type);
int32_t trtx_pooling_layer_get_pooling_type(TrtxLayer const *l);
void trtx_pooling_layer_set_blend_factor(TrtxLayer *l, float blend_factor);
float trtx_pooling_layer_get_blend_factor(TrtxLayer const *l);
void trtx_pooling_layer_set_average_count_excludes_padding(TrtxLayer *l, int32_t exclusive);
int32_t trtx_pooling_layer_get_average_count_excludes_padding(TrtxLayer const *l);
void trtx_pooling_layer_set_pre_padding(TrtxLayer *l, TrtxDims const *padding);
TrtxDims trtx_pooling_layer_get_pre_padding(TrtxLayer const *l);
void trtx_pooling_layer_set_post_padding(TrtxLayer *l, TrtxDims const *padding);
TrtxDims trtx_pooling_layer_get_post_padding(TrtxLayer const *l);
void trtx_pooling_layer_set_padding_mode(TrtxLayer *l, int32_t padding_mode);
int32_t trtx_pooling_layer_get_padding_mode(TrtxLayer const *l);
void trtx_pooling_layer_set_window_size_nd(TrtxLayer *l, TrtxDims const *window_size);
TrtxDims trtx_pooling_layer_get_window_size_nd(TrtxLayer const *l);
void trtx_pooling_layer_set_stride_nd(TrtxLayer *l, TrtxDims const *stride);
TrtxDims trtx_pooling_layer_get_stride_nd(TrtxLayer const *l);
void trtx_pooling_layer_set_padding_nd(TrtxLayer *l, TrtxDims const *padding);
TrtxDims trtx_pooling_layer_get_padding_nd(TrtxLayer const *l);

/* --- IDynamicQuantizeLayer --- */
void trtx_dynamic_quantize_layer_set_axis(TrtxLayer *l, int32_t axis);
int32_t trtx_dynamic_quantize_layer_get_axis(TrtxLayer const *l);
void trtx_dynamic_quantize_layer_set_block_shape(TrtxLayer *l, TrtxDims const *shape);
TrtxDims trtx_dynamic_quantize_layer_get_block_shape(TrtxLayer const *l);
void trtx_dynamic_quantize_layer_set_block_size(TrtxLayer *l, int32_t size);
int32_t trtx_dynamic_quantize_layer_get_block_size(TrtxLayer const *l);
void trtx_dynamic_quantize_layer_set_to_type(TrtxLayer *l, int32_t to_type);
int32_t trtx_dynamic_quantize_layer_get_to_type(TrtxLayer const *l);
void trtx_dynamic_quantize_layer_set_scale_type(TrtxLayer *l, int32_t scale_type);
int32_t trtx_dynamic_quantize_layer_get_scale_type(TrtxLayer const *l);

/* --- IQuantizeLayer --- */
void trtx_quantize_layer_set_axis(TrtxLayer *l, int32_t axis);
int32_t trtx_quantize_layer_get_axis(TrtxLayer const *l);
int32_t trtx_quantize_layer_set_block_shape(TrtxLayer *l, TrtxDims const *shape);
TrtxDims trtx_quantize_layer_get_block_shape(TrtxLayer const *l);
void trtx_quantize_layer_set_to_type(TrtxLayer *l, int32_t to_type);
int32_t trtx_quantize_layer_get_to_type(TrtxLayer const *l);

/* --- IDequantizeLayer --- */
void trtx_dequantize_layer_set_axis(TrtxLayer *l, int32_t axis);
int32_t trtx_dequantize_layer_get_axis(TrtxLayer const *l);
int32_t trtx_dequantize_layer_set_block_shape(TrtxLayer *l, TrtxDims const *shape);
TrtxDims trtx_dequantize_layer_get_block_shape(TrtxLayer const *l);
void trtx_dequantize_layer_set_to_type(TrtxLayer *l, int32_t to_type);
int32_t trtx_dequantize_layer_get_to_type(TrtxLayer const *l);

/* --- IConcatenationLayer --- */
void trtx_concatenation_layer_set_axis(TrtxLayer *l, int32_t axis);

/* --- INormalizationLayer --- */
void trtx_normalization_layer_set_epsilon(TrtxLayer *l, float eps);
float trtx_normalization_layer_get_epsilon(TrtxLayer const *l);
void trtx_normalization_layer_set_axes(TrtxLayer *l, uint32_t axes);
uint32_t trtx_normalization_layer_get_axes(TrtxLayer const *l);
void trtx_normalization_layer_set_nb_groups(TrtxLayer *l, int64_t groups);
int64_t trtx_normalization_layer_get_nb_groups(TrtxLayer const *l);
int32_t trtx_normalization_layer_is_v2(TrtxLayer const *l);

/* --- ISoftMaxLayer --- */
void trtx_softmax_layer_set_axes(TrtxLayer *l, uint32_t axes);

/* --- IGridSampleLayer --- */
void trtx_grid_sample_layer_set_interpolation_mode(TrtxLayer *l, int32_t mode);
int32_t trtx_grid_sample_layer_get_interpolation_mode(TrtxLayer const *l);
void trtx_grid_sample_layer_set_sample_mode(TrtxLayer *l, int32_t mode);
int32_t trtx_grid_sample_layer_get_sample_mode(TrtxLayer const *l);
void trtx_grid_sample_layer_set_align_corners(TrtxLayer *l, int32_t align_corners);
int32_t trtx_grid_sample_layer_get_align_corners(TrtxLayer const *l);

/* --- ICastLayer --- */
void trtx_cast_layer_set_to_type(TrtxLayer *l, int32_t to_type);
int32_t trtx_cast_layer_get_to_type(TrtxLayer const *l);

/* --- IIteratorLayer --- */
void trtx_iterator_layer_set_axis(TrtxLayer *l, int32_t axis);
void trtx_iterator_layer_set_reverse(TrtxLayer *l, int32_t reverse);

/* --- ILoopOutputLayer --- */
int32_t trtx_loop_output_layer_get_loop_output(TrtxLayer const *l);
void trtx_loop_output_layer_set_axis(TrtxLayer *l, int32_t axis);

/* --- ITripLimitLayer --- */
int32_t trtx_trip_limit_layer_get_trip_limit(TrtxLayer const *l);

/* --- IMoELayer --- */
void trtx_moe_layer_set_gated_weights(
    TrtxLayer *l, TrtxTensor *gate, TrtxTensor *up, TrtxTensor *down, int32_t act_type);
void trtx_moe_layer_set_gated_biases(
    TrtxLayer *l, TrtxTensor *gate, TrtxTensor *up, TrtxTensor *down);
void trtx_moe_layer_set_activation_type(TrtxLayer *l, int32_t act_type);
int32_t trtx_moe_layer_get_activation_type(TrtxLayer const *l);
void trtx_moe_layer_set_quantization_static(
    TrtxLayer *l, TrtxTensor *fc_down_activation_scale, int32_t data_type);
void trtx_moe_layer_set_quantization_dynamic_dbl_q(
    TrtxLayer *l, TrtxTensor *fc_down_activation_dbl_q_scale, int32_t data_type,
    TrtxDims const *block_shape, int32_t dyn_q_output_scale_type);
void trtx_moe_layer_set_quantization_to_type(TrtxLayer *l, int32_t type_);
int32_t trtx_moe_layer_get_quantization_to_type(TrtxLayer const *l);
void trtx_moe_layer_set_quantization_block_shape(TrtxLayer *l, TrtxDims const *shape);
TrtxDims trtx_moe_layer_get_quantization_block_shape(TrtxLayer const *l);
void trtx_moe_layer_set_dyn_q_output_scale_type(TrtxLayer *l, int32_t type_);
int32_t trtx_moe_layer_get_dyn_q_output_scale_type(TrtxLayer const *l);
void trtx_moe_layer_set_swiglu_params(TrtxLayer *l, float limit, float alpha, float beta);
void trtx_moe_layer_set_swiglu_param_limit(TrtxLayer *l, float limit);
float trtx_moe_layer_get_swiglu_param_limit(TrtxLayer const *l);
void trtx_moe_layer_set_swiglu_param_alpha(TrtxLayer *l, float alpha);
float trtx_moe_layer_get_swiglu_param_alpha(TrtxLayer const *l);
void trtx_moe_layer_set_swiglu_param_beta(TrtxLayer *l, float beta);
float trtx_moe_layer_get_swiglu_param_beta(TrtxLayer const *l);

/* --- IAttention --- */
int32_t trtx_attention_set_normalization_operation(TrtxAttention *a, int32_t op);
int32_t trtx_attention_get_normalization_operation(TrtxAttention const *a);
int32_t trtx_attention_set_mask(TrtxAttention *a, TrtxTensor *mask);
TrtxTensor *trtx_attention_get_mask(TrtxAttention *a);
int32_t trtx_attention_set_causal(TrtxAttention *a, int32_t is_causal);
int32_t trtx_attention_get_causal(TrtxAttention const *a);
int32_t trtx_attention_set_decomposable(TrtxAttention *a, int32_t decomposable);
int32_t trtx_attention_get_decomposable(TrtxAttention const *a);
int32_t trtx_attention_set_input(TrtxAttention *a, int32_t index, TrtxTensor *input);
TrtxTensor *trtx_attention_get_input(TrtxAttention const *a, int32_t index);
TrtxTensor *trtx_attention_get_output(TrtxAttention const *a, int32_t index);
int32_t trtx_attention_get_nb_inputs(TrtxAttention const *a);
int32_t trtx_attention_get_nb_outputs(TrtxAttention const *a);
int32_t trtx_attention_set_name(TrtxAttention *a, char const *name);
char const *trtx_attention_get_name(TrtxAttention const *a);
int32_t trtx_attention_set_normalization_quantize_scale(TrtxAttention *a, TrtxTensor *t);
TrtxTensor *trtx_attention_get_normalization_quantize_scale(TrtxAttention const *a);
int32_t trtx_attention_set_normalization_quantize_to_type(TrtxAttention *a, int32_t type_);
int32_t trtx_attention_get_normalization_quantize_to_type(TrtxAttention const *a);
int32_t trtx_attention_set_metadata(TrtxAttention *a, char const *metadata);
char const *trtx_attention_get_metadata(TrtxAttention const *a);
int32_t trtx_attention_set_nb_ranks(TrtxAttention *a, int32_t nb_ranks);
int32_t trtx_attention_get_nb_ranks(TrtxAttention const *a);

/* --- ILoop --- */
TrtxLayer *trtx_loop_add_recurrence(TrtxLoop *loop, TrtxTensor *initial_value);
TrtxLayer *trtx_loop_add_trip_limit(TrtxLoop *loop, TrtxTensor *tensor, int32_t limit);
TrtxLayer *trtx_loop_add_iterator(TrtxLoop *loop, TrtxTensor *tensor, int32_t axis, int32_t reverse);
TrtxLayer *trtx_loop_add_loop_output(TrtxLoop *loop, TrtxTensor *tensor, int32_t output_kind, int32_t axis);

/* --- IIfConditional --- */
TrtxLayer *trtx_if_conditional_set_condition(TrtxIfConditional *c, TrtxTensor *condition);
TrtxLayer *trtx_if_conditional_add_input(TrtxIfConditional *c, TrtxTensor *input);
TrtxLayer *trtx_if_conditional_add_output(TrtxIfConditional *c, TrtxTensor *true_output, TrtxTensor *false_output);

/* ============================================================================
 * INetworkDefinition - https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_network_definition.html
 *
 * Owned by the IBuilder; do NOT destroy here.
 * ============================================================================ */

TrtxTensor *trtx_network_add_input(
    TrtxNetworkDefinition *net, char const *name, int32_t data_type, TrtxDims const *dims);
void trtx_network_mark_output(TrtxNetworkDefinition *net, TrtxTensor *tensor);
int32_t trtx_network_mark_debug(TrtxNetworkDefinition *net, TrtxTensor *tensor);
int32_t trtx_network_is_debug_tensor(TrtxNetworkDefinition const *net, TrtxTensor const *tensor);
int32_t trtx_network_get_nb_inputs(TrtxNetworkDefinition const *net);
int32_t trtx_network_get_nb_outputs(TrtxNetworkDefinition const *net);
int32_t trtx_network_get_nb_layers(TrtxNetworkDefinition const *net);
TrtxTensor *trtx_network_get_input(TrtxNetworkDefinition const *net, int32_t index);
TrtxTensor *trtx_network_get_output(TrtxNetworkDefinition const *net, int32_t index);
TrtxLayer *trtx_network_get_layer(TrtxNetworkDefinition const *net, int32_t index);

/* IErrorRecorder is a virtual interface; the trtx_create_error_recorder bridge
 * produces a pointer suitable for this. */
void trtx_network_set_error_recorder(TrtxNetworkDefinition *net, void *recorder);

/* Layer factories. Each returns a TrtxLayer* (the .cpp casts back internally
 * to the appropriate concrete subclass for any per-class accessors). All
 * input/scale/etc Tensors must come from this same network. */

TrtxLayer *trtx_network_add_activation(TrtxNetworkDefinition *net, TrtxTensor *input, int32_t activation_type);
TrtxLayer *trtx_network_add_unary(TrtxNetworkDefinition *net, TrtxTensor *input, int32_t op);
TrtxLayer *trtx_network_add_identity(TrtxNetworkDefinition *net, TrtxTensor *input);
TrtxLayer *trtx_network_add_shape(TrtxNetworkDefinition *net, TrtxTensor *input);
TrtxLayer *trtx_network_add_cast(TrtxNetworkDefinition *net, TrtxTensor *input, int32_t to_type);
TrtxLayer *trtx_network_add_element_wise(TrtxNetworkDefinition *net, TrtxTensor *a, TrtxTensor *b, int32_t op);
TrtxLayer *trtx_network_add_pooling_nd(TrtxNetworkDefinition *net, TrtxTensor *input, int32_t pooling_type, TrtxDims const *window);
TrtxLayer *trtx_network_add_shuffle(TrtxNetworkDefinition *net, TrtxTensor *input);
TrtxLayer *trtx_network_add_matrix_multiply(TrtxNetworkDefinition *net, TrtxTensor *a, int32_t op0, TrtxTensor *b, int32_t op1);
TrtxLayer *trtx_network_add_convolution_nd(
    TrtxNetworkDefinition *net, TrtxTensor *input, int64_t nb_output_maps,
    TrtxDims const *kernel_size, TrtxWeights kernel, TrtxWeights bias);
TrtxLayer *trtx_network_add_deconvolution_nd(
    TrtxNetworkDefinition *net, TrtxTensor *input, int64_t nb_output_maps,
    TrtxDims const *kernel_size, TrtxWeights kernel, TrtxWeights bias);
TrtxLayer *trtx_network_add_concatenation(
    TrtxNetworkDefinition *net, TrtxTensor *const *inputs, int32_t nb_inputs);
TrtxLayer *trtx_network_add_constant(
    TrtxNetworkDefinition *net, TrtxDims const *dims, TrtxWeights weights);
TrtxLayer *trtx_network_add_softmax(TrtxNetworkDefinition *net, TrtxTensor *input);
TrtxLayer *trtx_network_add_scale(
    TrtxNetworkDefinition *net, TrtxTensor *input, int32_t mode,
    TrtxWeights shift, TrtxWeights scale, TrtxWeights power);
TrtxLayer *trtx_network_add_reduce(TrtxNetworkDefinition *net, TrtxTensor *input, int32_t op, uint32_t axes, int32_t keep_dims);
TrtxLayer *trtx_network_add_cumulative(TrtxNetworkDefinition *net, TrtxTensor *input, TrtxTensor *axis_tensor, int32_t op, int32_t exclusive, int32_t reverse);
TrtxLayer *trtx_network_add_slice(TrtxNetworkDefinition *net, TrtxTensor *input, TrtxDims const *start, TrtxDims const *size, TrtxDims const *stride);
TrtxLayer *trtx_network_add_top_k(TrtxNetworkDefinition *net, TrtxTensor *input, int32_t op, int32_t k, uint32_t axes);
TrtxLayer *trtx_network_add_resize(TrtxNetworkDefinition *net, TrtxTensor *input);
TrtxLayer *trtx_network_add_gather(TrtxNetworkDefinition *net, TrtxTensor *data, TrtxTensor *indices, int32_t axis);
TrtxLayer *trtx_network_add_scatter(TrtxNetworkDefinition *net, TrtxTensor *data, TrtxTensor *indices, TrtxTensor *updates, int32_t mode);
TrtxLayer *trtx_network_add_quantize(TrtxNetworkDefinition *net, TrtxTensor *input, TrtxTensor *scale, int32_t output_type);
TrtxLayer *trtx_network_add_dequantize(TrtxNetworkDefinition *net, TrtxTensor *input, TrtxTensor *scale, int32_t output_type);
TrtxLayer *trtx_network_add_select(TrtxNetworkDefinition *net, TrtxTensor *condition, TrtxTensor *then_input, TrtxTensor *else_input);
TrtxLayer *trtx_network_add_padding_nd(TrtxNetworkDefinition *net, TrtxTensor *input, TrtxDims const *pre, TrtxDims const *post);
TrtxLayer *trtx_network_add_assertion(TrtxNetworkDefinition *net, TrtxTensor *condition, char const *message);
TrtxLoop *trtx_network_add_loop(TrtxNetworkDefinition *net);
TrtxIfConditional *trtx_network_add_if_conditional(TrtxNetworkDefinition *net);
TrtxAttention *trtx_network_add_attention(
    TrtxNetworkDefinition *net, TrtxTensor *query, TrtxTensor *key, TrtxTensor *value,
    int32_t norm_op, int32_t causal);
TrtxLayer *trtx_network_add_moe(TrtxNetworkDefinition *net, TrtxTensor *hidden_states, TrtxTensor *selected_experts, TrtxTensor *scores);
TrtxLayer *trtx_network_add_dist_collective(
    TrtxNetworkDefinition *net, TrtxTensor *input, int32_t dist_op, int32_t reduce_op,
    int64_t root, int64_t const *groups, int64_t group_size);
TrtxLayer *trtx_network_add_normalization(
    TrtxNetworkDefinition *net, TrtxTensor *input, TrtxTensor *scale, TrtxTensor *bias, uint32_t axes_mask);
TrtxLayer *trtx_network_add_normalization_v2(
    TrtxNetworkDefinition *net, TrtxTensor *input, TrtxTensor *scale, TrtxTensor *bias, uint32_t axes_mask);
TrtxLayer *trtx_network_add_grid_sample(TrtxNetworkDefinition *net, TrtxTensor *input, TrtxTensor *grid);

#ifdef __cplusplus
}
#endif

#endif /* TRTX_SHIM_H */
