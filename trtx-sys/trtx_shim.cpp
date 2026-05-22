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
#include <NvOnnxParser.h>

#include <cstring>

/* TrtxDims must be ABI-identical to nvinfer1::Dims64 so we can pass by value. */
static_assert(sizeof(TrtxDims) == sizeof(nvinfer1::Dims64),
              "TrtxDims size mismatch with nvinfer1::Dims64");
static_assert(offsetof(TrtxDims, nb_dims) == offsetof(nvinfer1::Dims64, nbDims),
              "TrtxDims layout mismatch");
static_assert(offsetof(TrtxDims, d) == offsetof(nvinfer1::Dims64, d),
              "TrtxDims layout mismatch");

/* TrtxWeights must be ABI-identical to nvinfer1::Weights. */
static_assert(sizeof(TrtxWeights) == sizeof(nvinfer1::Weights),
              "TrtxWeights size mismatch with nvinfer1::Weights");

namespace {

/* Cast helpers. Each Trtx<Foo>* is a reinterpret of nvinfer1::I<Foo>*. */

#define TRTX_AS(Cls, Opaque)                                                   \
    inline nvinfer1::Cls *as(Opaque *p) {                                      \
        return reinterpret_cast<nvinfer1::Cls *>(p);                           \
    }                                                                          \
    inline nvinfer1::Cls const *as(Opaque const *p) {                          \
        return reinterpret_cast<nvinfer1::Cls const *>(p);                     \
    }

TRTX_AS(IHostMemory, TrtxHostMemory)
TRTX_AS(IEngineInspector, TrtxEngineInspector)
TRTX_AS(ISerializationConfig, TrtxSerializationConfig)
TRTX_AS(IOptimizationProfile, TrtxOptimizationProfile)
TRTX_AS(ITensor, TrtxTensor)
TRTX_AS(ILayer, TrtxLayer)

#undef TRTX_AS

/* Cast a TrtxLayer to a specific I*Layer subclass. All I*Layer types derive
 * from ILayer, so the pointer adjustments are no-ops in single-inheritance
 * (which is what nvinfer1 uses). reinterpret_cast is therefore sufficient. */
#define TRTX_AS_LAYER_SUBCLASS(Cls)                                            \
    inline nvinfer1::Cls *as_##Cls(TrtxLayer *p) {                             \
        return reinterpret_cast<nvinfer1::Cls *>(p);                           \
    }                                                                          \
    inline nvinfer1::Cls const *as_##Cls(TrtxLayer const *p) {                 \
        return reinterpret_cast<nvinfer1::Cls const *>(p);                     \
    }

TRTX_AS_LAYER_SUBCLASS(IShuffleLayer)
TRTX_AS_LAYER_SUBCLASS(IResizeLayer)
TRTX_AS_LAYER_SUBCLASS(IGatherLayer)
TRTX_AS_LAYER_SUBCLASS(IScatterLayer)
TRTX_AS_LAYER_SUBCLASS(IConvolutionLayer)
TRTX_AS_LAYER_SUBCLASS(IDeconvolutionLayer)
TRTX_AS_LAYER_SUBCLASS(IPoolingLayer)
TRTX_AS_LAYER_SUBCLASS(IDynamicQuantizeLayer)
TRTX_AS_LAYER_SUBCLASS(IQuantizeLayer)
TRTX_AS_LAYER_SUBCLASS(IDequantizeLayer)
TRTX_AS_LAYER_SUBCLASS(IConcatenationLayer)
TRTX_AS_LAYER_SUBCLASS(INormalizationLayer)
TRTX_AS_LAYER_SUBCLASS(ISoftMaxLayer)
TRTX_AS_LAYER_SUBCLASS(IGridSampleLayer)
TRTX_AS_LAYER_SUBCLASS(ICastLayer)
TRTX_AS_LAYER_SUBCLASS(IIteratorLayer)
TRTX_AS_LAYER_SUBCLASS(ILoopOutputLayer)
TRTX_AS_LAYER_SUBCLASS(ITripLimitLayer)
TRTX_AS_LAYER_SUBCLASS(IMoELayer)

#undef TRTX_AS_LAYER_SUBCLASS

inline nvinfer1::IAttention *as_attn(TrtxAttention *p) {
    return reinterpret_cast<nvinfer1::IAttention *>(p);
}
inline nvinfer1::IAttention const *as_attn(TrtxAttention const *p) {
    return reinterpret_cast<nvinfer1::IAttention const *>(p);
}
inline nvinfer1::ILoop *as_loop(TrtxLoop *p) {
    return reinterpret_cast<nvinfer1::ILoop *>(p);
}
inline nvinfer1::IIfConditional *as_if(TrtxIfConditional *p) {
    return reinterpret_cast<nvinfer1::IIfConditional *>(p);
}
inline nvinfer1::ITensor &tensor_ref(TrtxTensor *p) {
    return *reinterpret_cast<nvinfer1::ITensor *>(p);
}
inline nvinfer1::INetworkDefinition *as_net(TrtxNetworkDefinition *p) {
    return reinterpret_cast<nvinfer1::INetworkDefinition *>(p);
}
inline nvinfer1::INetworkDefinition const *as_net(TrtxNetworkDefinition const *p) {
    return reinterpret_cast<nvinfer1::INetworkDefinition const *>(p);
}
inline nvinfer1::IBuilder *as_builder(TrtxBuilder *p) {
    return reinterpret_cast<nvinfer1::IBuilder *>(p);
}
inline nvinfer1::IBuilderConfig *as_bcfg(TrtxBuilderConfig *p) {
    return reinterpret_cast<nvinfer1::IBuilderConfig *>(p);
}
inline nvinfer1::IBuilderConfig const *as_bcfg(TrtxBuilderConfig const *p) {
    return reinterpret_cast<nvinfer1::IBuilderConfig const *>(p);
}
inline nvinfer1::IRuntime *as_rt(TrtxRuntime *p) {
    return reinterpret_cast<nvinfer1::IRuntime *>(p);
}
inline nvinfer1::ICudaEngine *as_engine(TrtxCudaEngine *p) {
    return reinterpret_cast<nvinfer1::ICudaEngine *>(p);
}
inline nvinfer1::ICudaEngine const *as_engine(TrtxCudaEngine const *p) {
    return reinterpret_cast<nvinfer1::ICudaEngine const *>(p);
}
inline nvinfer1::IExecutionContext *as_ctx(TrtxExecutionContext *p) {
    return reinterpret_cast<nvinfer1::IExecutionContext *>(p);
}
inline nvinfer1::IExecutionContext const *as_ctx(TrtxExecutionContext const *p) {
    return reinterpret_cast<nvinfer1::IExecutionContext const *>(p);
}
inline nvinfer1::IRefitter *as_refitter(TrtxRefitter *p) {
    return reinterpret_cast<nvinfer1::IRefitter *>(p);
}
inline nvinfer1::IRefitter const *as_refitter(TrtxRefitter const *p) {
    return reinterpret_cast<nvinfer1::IRefitter const *>(p);
}
inline nvonnxparser::IParser *as_parser(TrtxOnnxParser *p) {
    return reinterpret_cast<nvonnxparser::IParser *>(p);
}

inline TrtxWeights to_trtx_weights(nvinfer1::Weights w) {
    TrtxWeights r;
    r.data_type = static_cast<int32_t>(w.type);
    r.values = w.values;
    r.count = w.count;
    return r;
}
inline nvinfer1::Weights to_weights(TrtxWeights w) {
    nvinfer1::Weights r;
    r.type = static_cast<nvinfer1::DataType>(w.data_type);
    r.values = w.values;
    r.count = w.count;
    return r;
}

inline nvinfer1::Dims64 const *as_dims(TrtxDims const *p) {
    return reinterpret_cast<nvinfer1::Dims64 const *>(p);
}

inline TrtxDims to_trtx_dims(nvinfer1::Dims64 const &d) {
    TrtxDims out;
    out.nb_dims = d.nbDims;
    std::memcpy(out.d, d.d, sizeof(out.d));
    return out;
}

} // namespace

extern "C" {

/* -------------------------------------------------------------------------- */
/* IHostMemory                                                                */
/* -------------------------------------------------------------------------- */

void const *trtx_host_memory_data(TrtxHostMemory const *mem) {
    return mem ? as(mem)->data() : nullptr;
}

size_t trtx_host_memory_size(TrtxHostMemory const *mem) {
    return mem ? as(mem)->size() : 0;
}

int32_t trtx_host_memory_type(TrtxHostMemory const *mem) {
    return mem ? static_cast<int32_t>(as(mem)->type()) : 0;
}

void trtx_host_memory_destroy(TrtxHostMemory *mem) {
    delete as(mem);
}

/* -------------------------------------------------------------------------- */
/* IEngineInspector                                                           */
/* -------------------------------------------------------------------------- */

char const *trtx_engine_inspector_get_layer_information(
    TrtxEngineInspector *insp, int32_t layer_index, int32_t format) {
    if (!insp) return nullptr;
    return as(insp)->getLayerInformation(
        layer_index, static_cast<nvinfer1::LayerInformationFormat>(format));
}

char const *trtx_engine_inspector_get_engine_information(
    TrtxEngineInspector const *insp, int32_t format) {
    if (!insp) return nullptr;
    return as(insp)->getEngineInformation(
        static_cast<nvinfer1::LayerInformationFormat>(format));
}

void trtx_engine_inspector_destroy(TrtxEngineInspector *insp) {
    delete as(insp);
}

/* -------------------------------------------------------------------------- */
/* ISerializationConfig                                                       */
/* -------------------------------------------------------------------------- */

int32_t trtx_serialization_config_set_flag(TrtxSerializationConfig *cfg, int32_t flag) {
    if (!cfg) return 0;
    return as(cfg)->setFlag(static_cast<nvinfer1::SerializationFlag>(flag)) ? 1 : 0;
}

int32_t trtx_serialization_config_clear_flag(TrtxSerializationConfig *cfg, int32_t flag) {
    if (!cfg) return 0;
    return as(cfg)->clearFlag(static_cast<nvinfer1::SerializationFlag>(flag)) ? 1 : 0;
}

int32_t trtx_serialization_config_get_flag(TrtxSerializationConfig const *cfg, int32_t flag) {
    if (!cfg) return 0;
    return as(cfg)->getFlag(static_cast<nvinfer1::SerializationFlag>(flag)) ? 1 : 0;
}

int32_t trtx_serialization_config_set_flags(TrtxSerializationConfig *cfg, uint32_t flags) {
    if (!cfg) return 0;
    return as(cfg)->setFlags(flags) ? 1 : 0;
}

uint32_t trtx_serialization_config_get_flags(TrtxSerializationConfig const *cfg) {
    if (!cfg) return 0;
    return as(cfg)->getFlags();
}

void trtx_serialization_config_destroy(TrtxSerializationConfig *cfg) {
    delete as(cfg);
}

/* -------------------------------------------------------------------------- */
/* IOptimizationProfile                                                       */
/* -------------------------------------------------------------------------- */

int32_t trtx_optimization_profile_set_dimensions(
    TrtxOptimizationProfile *prof, char const *input_name, int32_t select,
    TrtxDims const *dims) {
    if (!prof || !input_name || !dims) return 0;
    return as(prof)->setDimensions(
               input_name,
               static_cast<nvinfer1::OptProfileSelector>(select),
               *as_dims(dims))
               ? 1
               : 0;
}

TrtxDims trtx_optimization_profile_get_dimensions(
    TrtxOptimizationProfile const *prof, char const *input_name, int32_t select) {
    TrtxDims out{};
    if (!prof || !input_name) return out;
    nvinfer1::Dims64 d = as(prof)->getDimensions(
        input_name, static_cast<nvinfer1::OptProfileSelector>(select));
    return to_trtx_dims(d);
}

int32_t trtx_optimization_profile_set_shape_values_v2(
    TrtxOptimizationProfile *prof, char const *input_name, int32_t select,
    int64_t const *values, int32_t nb_values) {
    if (!prof || !input_name) return 0;
    return as(prof)->setShapeValuesV2(
               input_name,
               static_cast<nvinfer1::OptProfileSelector>(select),
               values, nb_values)
               ? 1
               : 0;
}

int32_t trtx_optimization_profile_set_extra_memory_target(
    TrtxOptimizationProfile *prof, float target) {
    if (!prof) return 0;
    return as(prof)->setExtraMemoryTarget(target) ? 1 : 0;
}

float trtx_optimization_profile_get_extra_memory_target(
    TrtxOptimizationProfile const *prof) {
    return prof ? as(prof)->getExtraMemoryTarget() : 0.0f;
}

int32_t trtx_optimization_profile_is_valid(TrtxOptimizationProfile const *prof) {
    return prof ? (as(prof)->isValid() ? 1 : 0) : 0;
}

/* -------------------------------------------------------------------------- */
/* ITensor                                                                    */
/* -------------------------------------------------------------------------- */

char const *trtx_tensor_get_name(TrtxTensor const *t) {
    return t ? as(t)->getName() : nullptr;
}

void trtx_tensor_set_name(TrtxTensor *t, char const *name) {
    if (t && name) as(t)->setName(name);
}

void trtx_tensor_set_dimension_name(TrtxTensor *t, int32_t index, char const *name) {
    if (t && name) as(t)->setDimensionName(index, name);
}

void trtx_tensor_set_dimensions(TrtxTensor *t, TrtxDims const *dims) {
    if (t && dims) as(t)->setDimensions(*as_dims(dims));
}

TrtxDims trtx_tensor_get_dimensions(TrtxTensor const *t) {
    TrtxDims out{};
    if (!t) return out;
    nvinfer1::Dims64 d = as(t)->getDimensions();
    return to_trtx_dims(d);
}

int32_t trtx_tensor_get_type(TrtxTensor const *t) {
    return t ? static_cast<int32_t>(as(t)->getType()) : 0;
}

int32_t trtx_tensor_is_execution_tensor(TrtxTensor const *t) {
    return t ? (as(t)->isExecutionTensor() ? 1 : 0) : 0;
}

int32_t trtx_tensor_is_shape_tensor(TrtxTensor const *t) {
    return t ? (as(t)->isShapeTensor() ? 1 : 0) : 0;
}

int32_t trtx_tensor_is_network_input(TrtxTensor const *t) {
    return t ? (as(t)->isNetworkInput() ? 1 : 0) : 0;
}

int32_t trtx_tensor_is_network_output(TrtxTensor const *t) {
    return t ? (as(t)->isNetworkOutput() ? 1 : 0) : 0;
}

void trtx_tensor_set_allowed_formats(TrtxTensor *t, uint32_t formats) {
    if (t) as(t)->setAllowedFormats(formats);
}

/* -------------------------------------------------------------------------- */
/* ILayer base methods                                                        */
/* -------------------------------------------------------------------------- */

char const *trtx_layer_get_name(TrtxLayer const *l) {
    return l ? as(l)->getName() : nullptr;
}

void trtx_layer_set_name(TrtxLayer *l, char const *name) {
    if (l && name) as(l)->setName(name);
}

int32_t trtx_layer_get_type(TrtxLayer const *l) {
    return l ? static_cast<int32_t>(as(l)->getType()) : 0;
}

int32_t trtx_layer_get_nb_inputs(TrtxLayer const *l) {
    return l ? as(l)->getNbInputs() : 0;
}

int32_t trtx_layer_get_nb_outputs(TrtxLayer const *l) {
    return l ? as(l)->getNbOutputs() : 0;
}

TrtxTensor *trtx_layer_get_input(TrtxLayer const *l, int32_t index) {
    return l ? reinterpret_cast<TrtxTensor *>(as(l)->getInput(index)) : nullptr;
}

TrtxTensor *trtx_layer_get_output(TrtxLayer const *l, int32_t index) {
    return l ? reinterpret_cast<TrtxTensor *>(as(l)->getOutput(index)) : nullptr;
}

void trtx_layer_set_input(TrtxLayer *l, int32_t index, TrtxTensor *tensor) {
    if (l && tensor) as(l)->setInput(index, *as(tensor));
}

void trtx_layer_set_metadata(TrtxLayer *l, char const *metadata) {
    if (l && metadata) as(l)->setMetadata(metadata);
}

char const *trtx_layer_get_metadata(TrtxLayer const *l) {
    return l ? as(l)->getMetadata() : nullptr;
}

/* -------------------------------------------------------------------------- */
/* IShuffleLayer                                                              */
/* -------------------------------------------------------------------------- */

void trtx_shuffle_layer_set_reshape_dimensions(TrtxLayer *l, TrtxDims const *dims) {
    if (l && dims) as_IShuffleLayer(l)->setReshapeDimensions(*as_dims(dims));
}

void trtx_shuffle_layer_set_first_transpose(TrtxLayer *l, int32_t const order[8]) {
    if (!l || !order) return;
    nvinfer1::Permutation p{};
    for (int i = 0; i < 8; ++i) p.order[i] = order[i];
    as_IShuffleLayer(l)->setFirstTranspose(p);
}

void trtx_shuffle_layer_set_second_transpose(TrtxLayer *l, int32_t const order[8]) {
    if (!l || !order) return;
    nvinfer1::Permutation p{};
    for (int i = 0; i < 8; ++i) p.order[i] = order[i];
    as_IShuffleLayer(l)->setSecondTranspose(p);
}

/* -------------------------------------------------------------------------- */
/* IResizeLayer                                                               */
/* -------------------------------------------------------------------------- */

void trtx_resize_layer_set_output_dimensions(TrtxLayer *l, TrtxDims const *dims) {
    if (l && dims) as_IResizeLayer(l)->setOutputDimensions(*as_dims(dims));
}

TrtxDims trtx_resize_layer_get_output_dimensions(TrtxLayer const *l) {
    if (!l) return TrtxDims{};
    return to_trtx_dims(as_IResizeLayer(l)->getOutputDimensions());
}

void trtx_resize_layer_set_scales(TrtxLayer *l, float const *scales, int32_t n) {
    if (l) as_IResizeLayer(l)->setScales(scales, n);
}

int32_t trtx_resize_layer_get_scales(TrtxLayer const *l, int32_t size, float *out) {
    return l ? as_IResizeLayer(l)->getScales(size, out) : 0;
}

void trtx_resize_layer_set_resize_mode(TrtxLayer *l, int32_t mode) {
    if (l) as_IResizeLayer(l)->setResizeMode(static_cast<nvinfer1::InterpolationMode>(mode));
}

int32_t trtx_resize_layer_get_resize_mode(TrtxLayer const *l) {
    return l ? static_cast<int32_t>(as_IResizeLayer(l)->getResizeMode()) : 0;
}

void trtx_resize_layer_set_coordinate_transformation(TrtxLayer *l, int32_t mode) {
    if (l) as_IResizeLayer(l)->setCoordinateTransformation(
        static_cast<nvinfer1::ResizeCoordinateTransformation>(mode));
}

int32_t trtx_resize_layer_get_coordinate_transformation(TrtxLayer const *l) {
    return l ? static_cast<int32_t>(as_IResizeLayer(l)->getCoordinateTransformation()) : 0;
}

void trtx_resize_layer_set_selector_for_single_pixel(TrtxLayer *l, int32_t mode) {
    if (l) as_IResizeLayer(l)->setSelectorForSinglePixel(
        static_cast<nvinfer1::ResizeSelector>(mode));
}

int32_t trtx_resize_layer_get_selector_for_single_pixel(TrtxLayer const *l) {
    return l ? static_cast<int32_t>(as_IResizeLayer(l)->getSelectorForSinglePixel()) : 0;
}

void trtx_resize_layer_set_nearest_rounding(TrtxLayer *l, int32_t mode) {
    if (l) as_IResizeLayer(l)->setNearestRounding(
        static_cast<nvinfer1::ResizeRoundMode>(mode));
}

int32_t trtx_resize_layer_get_nearest_rounding(TrtxLayer const *l) {
    return l ? static_cast<int32_t>(as_IResizeLayer(l)->getNearestRounding()) : 0;
}

void trtx_resize_layer_set_cubic_coeff(TrtxLayer *l, float a) {
    if (l) as_IResizeLayer(l)->setCubicCoeff(a);
}

float trtx_resize_layer_get_cubic_coeff(TrtxLayer const *l) {
    return l ? as_IResizeLayer(l)->getCubicCoeff() : 0.0f;
}

void trtx_resize_layer_set_exclude_outside(TrtxLayer *l, int32_t exclude) {
    if (l) as_IResizeLayer(l)->setExcludeOutside(exclude != 0);
}

int32_t trtx_resize_layer_get_exclude_outside(TrtxLayer const *l) {
    return l ? (as_IResizeLayer(l)->getExcludeOutside() ? 1 : 0) : 0;
}

/* -------------------------------------------------------------------------- */
/* IGatherLayer / IScatterLayer                                               */
/* -------------------------------------------------------------------------- */

void trtx_gather_layer_set_mode(TrtxLayer *l, int32_t mode) {
    if (l) as_IGatherLayer(l)->setMode(static_cast<nvinfer1::GatherMode>(mode));
}

void trtx_scatter_layer_set_mode(TrtxLayer *l, int32_t mode) {
    if (l) as_IScatterLayer(l)->setMode(static_cast<nvinfer1::ScatterMode>(mode));
}

void trtx_scatter_layer_set_axis(TrtxLayer *l, int32_t axis) {
    if (l) as_IScatterLayer(l)->setAxis(axis);
}

/* -------------------------------------------------------------------------- */
/* IConvolutionLayer                                                          */
/* -------------------------------------------------------------------------- */

void trtx_convolution_layer_set_stride_nd(TrtxLayer *l, TrtxDims const *stride) {
    if (l && stride) as_IConvolutionLayer(l)->setStrideNd(*as_dims(stride));
}

void trtx_convolution_layer_set_padding_nd(TrtxLayer *l, TrtxDims const *padding) {
    if (l && padding) as_IConvolutionLayer(l)->setPaddingNd(*as_dims(padding));
}

void trtx_convolution_layer_set_dilation_nd(TrtxLayer *l, TrtxDims const *dilation) {
    if (l && dilation) as_IConvolutionLayer(l)->setDilationNd(*as_dims(dilation));
}

void trtx_convolution_layer_set_nb_groups(TrtxLayer *l, int64_t num_groups) {
    if (l) as_IConvolutionLayer(l)->setNbGroups(num_groups);
}

/* -------------------------------------------------------------------------- */
/* IDeconvolutionLayer                                                        */
/* -------------------------------------------------------------------------- */

void trtx_deconvolution_layer_set_stride_nd(TrtxLayer *l, TrtxDims const *stride) {
    if (l && stride) as_IDeconvolutionLayer(l)->setStrideNd(*as_dims(stride));
}

void trtx_deconvolution_layer_set_pre_padding(TrtxLayer *l, TrtxDims const *padding) {
    if (l && padding) as_IDeconvolutionLayer(l)->setPrePadding(*as_dims(padding));
}

void trtx_deconvolution_layer_set_post_padding(TrtxLayer *l, TrtxDims const *padding) {
    if (l && padding) as_IDeconvolutionLayer(l)->setPostPadding(*as_dims(padding));
}

void trtx_deconvolution_layer_set_dilation_nd(TrtxLayer *l, TrtxDims const *dilation) {
    if (l && dilation) as_IDeconvolutionLayer(l)->setDilationNd(*as_dims(dilation));
}

void trtx_deconvolution_layer_set_nb_groups(TrtxLayer *l, int64_t num_groups) {
    if (l) as_IDeconvolutionLayer(l)->setNbGroups(num_groups);
}

/* -------------------------------------------------------------------------- */
/* IPoolingLayer                                                              */
/* -------------------------------------------------------------------------- */

void trtx_pooling_layer_set_pooling_type(TrtxLayer *l, int32_t t) {
    if (l) as_IPoolingLayer(l)->setPoolingType(static_cast<nvinfer1::PoolingType>(t));
}
int32_t trtx_pooling_layer_get_pooling_type(TrtxLayer const *l) {
    return l ? static_cast<int32_t>(as_IPoolingLayer(l)->getPoolingType()) : 0;
}
void trtx_pooling_layer_set_blend_factor(TrtxLayer *l, float blend_factor) {
    if (l) as_IPoolingLayer(l)->setBlendFactor(blend_factor);
}
float trtx_pooling_layer_get_blend_factor(TrtxLayer const *l) {
    return l ? as_IPoolingLayer(l)->getBlendFactor() : 0.0f;
}
void trtx_pooling_layer_set_average_count_excludes_padding(TrtxLayer *l, int32_t exclusive) {
    if (l) as_IPoolingLayer(l)->setAverageCountExcludesPadding(exclusive != 0);
}
int32_t trtx_pooling_layer_get_average_count_excludes_padding(TrtxLayer const *l) {
    return l ? (as_IPoolingLayer(l)->getAverageCountExcludesPadding() ? 1 : 0) : 0;
}
void trtx_pooling_layer_set_pre_padding(TrtxLayer *l, TrtxDims const *padding) {
    if (l && padding) as_IPoolingLayer(l)->setPrePadding(*as_dims(padding));
}
TrtxDims trtx_pooling_layer_get_pre_padding(TrtxLayer const *l) {
    return l ? to_trtx_dims(as_IPoolingLayer(l)->getPrePadding()) : TrtxDims{};
}
void trtx_pooling_layer_set_post_padding(TrtxLayer *l, TrtxDims const *padding) {
    if (l && padding) as_IPoolingLayer(l)->setPostPadding(*as_dims(padding));
}
TrtxDims trtx_pooling_layer_get_post_padding(TrtxLayer const *l) {
    return l ? to_trtx_dims(as_IPoolingLayer(l)->getPostPadding()) : TrtxDims{};
}
void trtx_pooling_layer_set_padding_mode(TrtxLayer *l, int32_t mode) {
    if (l) as_IPoolingLayer(l)->setPaddingMode(static_cast<nvinfer1::PaddingMode>(mode));
}
int32_t trtx_pooling_layer_get_padding_mode(TrtxLayer const *l) {
    return l ? static_cast<int32_t>(as_IPoolingLayer(l)->getPaddingMode()) : 0;
}
void trtx_pooling_layer_set_window_size_nd(TrtxLayer *l, TrtxDims const *ws) {
    if (l && ws) as_IPoolingLayer(l)->setWindowSizeNd(*as_dims(ws));
}
TrtxDims trtx_pooling_layer_get_window_size_nd(TrtxLayer const *l) {
    return l ? to_trtx_dims(as_IPoolingLayer(l)->getWindowSizeNd()) : TrtxDims{};
}
void trtx_pooling_layer_set_stride_nd(TrtxLayer *l, TrtxDims const *stride) {
    if (l && stride) as_IPoolingLayer(l)->setStrideNd(*as_dims(stride));
}
TrtxDims trtx_pooling_layer_get_stride_nd(TrtxLayer const *l) {
    return l ? to_trtx_dims(as_IPoolingLayer(l)->getStrideNd()) : TrtxDims{};
}
void trtx_pooling_layer_set_padding_nd(TrtxLayer *l, TrtxDims const *padding) {
    if (l && padding) as_IPoolingLayer(l)->setPaddingNd(*as_dims(padding));
}
TrtxDims trtx_pooling_layer_get_padding_nd(TrtxLayer const *l) {
    return l ? to_trtx_dims(as_IPoolingLayer(l)->getPaddingNd()) : TrtxDims{};
}

/* -------------------------------------------------------------------------- */
/* IDynamicQuantizeLayer / IQuantizeLayer / IDequantizeLayer                  */
/* -------------------------------------------------------------------------- */

void trtx_dynamic_quantize_layer_set_axis(TrtxLayer *l, int32_t axis) {
    if (l) as_IDynamicQuantizeLayer(l)->setAxis(axis);
}
int32_t trtx_dynamic_quantize_layer_get_axis(TrtxLayer const *l) {
    return l ? as_IDynamicQuantizeLayer(l)->getAxis() : 0;
}
void trtx_dynamic_quantize_layer_set_block_shape(TrtxLayer *l, TrtxDims const *shape) {
    if (l && shape) as_IDynamicQuantizeLayer(l)->setBlockShape(*as_dims(shape));
}
TrtxDims trtx_dynamic_quantize_layer_get_block_shape(TrtxLayer const *l) {
    return l ? to_trtx_dims(as_IDynamicQuantizeLayer(l)->getBlockShape()) : TrtxDims{};
}
void trtx_dynamic_quantize_layer_set_block_size(TrtxLayer *l, int32_t size) {
    if (l) as_IDynamicQuantizeLayer(l)->setBlockSize(size);
}
int32_t trtx_dynamic_quantize_layer_get_block_size(TrtxLayer const *l) {
    return l ? as_IDynamicQuantizeLayer(l)->getBlockSize() : 0;
}
void trtx_dynamic_quantize_layer_set_to_type(TrtxLayer *l, int32_t to_type) {
    if (l) as_IDynamicQuantizeLayer(l)->setToType(static_cast<nvinfer1::DataType>(to_type));
}
int32_t trtx_dynamic_quantize_layer_get_to_type(TrtxLayer const *l) {
    return l ? static_cast<int32_t>(as_IDynamicQuantizeLayer(l)->getToType()) : 0;
}
void trtx_dynamic_quantize_layer_set_scale_type(TrtxLayer *l, int32_t scale_type) {
    if (l) as_IDynamicQuantizeLayer(l)->setScaleType(static_cast<nvinfer1::DataType>(scale_type));
}
int32_t trtx_dynamic_quantize_layer_get_scale_type(TrtxLayer const *l) {
    return l ? static_cast<int32_t>(as_IDynamicQuantizeLayer(l)->getScaleType()) : 0;
}

void trtx_quantize_layer_set_axis(TrtxLayer *l, int32_t axis) {
    if (l) as_IQuantizeLayer(l)->setAxis(axis);
}
int32_t trtx_quantize_layer_get_axis(TrtxLayer const *l) {
    return l ? as_IQuantizeLayer(l)->getAxis() : 0;
}
int32_t trtx_quantize_layer_set_block_shape(TrtxLayer *l, TrtxDims const *shape) {
    return (l && shape) ? (as_IQuantizeLayer(l)->setBlockShape(*as_dims(shape)) ? 1 : 0) : 0;
}
TrtxDims trtx_quantize_layer_get_block_shape(TrtxLayer const *l) {
    return l ? to_trtx_dims(as_IQuantizeLayer(l)->getBlockShape()) : TrtxDims{};
}
void trtx_quantize_layer_set_to_type(TrtxLayer *l, int32_t to_type) {
    if (l) as_IQuantizeLayer(l)->setToType(static_cast<nvinfer1::DataType>(to_type));
}
int32_t trtx_quantize_layer_get_to_type(TrtxLayer const *l) {
    return l ? static_cast<int32_t>(as_IQuantizeLayer(l)->getToType()) : 0;
}

void trtx_dequantize_layer_set_axis(TrtxLayer *l, int32_t axis) {
    if (l) as_IDequantizeLayer(l)->setAxis(axis);
}
int32_t trtx_dequantize_layer_get_axis(TrtxLayer const *l) {
    return l ? as_IDequantizeLayer(l)->getAxis() : 0;
}
int32_t trtx_dequantize_layer_set_block_shape(TrtxLayer *l, TrtxDims const *shape) {
    return (l && shape) ? (as_IDequantizeLayer(l)->setBlockShape(*as_dims(shape)) ? 1 : 0) : 0;
}
TrtxDims trtx_dequantize_layer_get_block_shape(TrtxLayer const *l) {
    return l ? to_trtx_dims(as_IDequantizeLayer(l)->getBlockShape()) : TrtxDims{};
}
void trtx_dequantize_layer_set_to_type(TrtxLayer *l, int32_t to_type) {
    if (l) as_IDequantizeLayer(l)->setToType(static_cast<nvinfer1::DataType>(to_type));
}
int32_t trtx_dequantize_layer_get_to_type(TrtxLayer const *l) {
    return l ? static_cast<int32_t>(as_IDequantizeLayer(l)->getToType()) : 0;
}

/* -------------------------------------------------------------------------- */
/* IConcatenationLayer                                                        */
/* -------------------------------------------------------------------------- */

void trtx_concatenation_layer_set_axis(TrtxLayer *l, int32_t axis) {
    if (l) as_IConcatenationLayer(l)->setAxis(axis);
}

/* -------------------------------------------------------------------------- */
/* INormalizationLayer                                                        */
/* -------------------------------------------------------------------------- */

void trtx_normalization_layer_set_epsilon(TrtxLayer *l, float eps) {
    if (l) as_INormalizationLayer(l)->setEpsilon(eps);
}
float trtx_normalization_layer_get_epsilon(TrtxLayer const *l) {
    return l ? as_INormalizationLayer(l)->getEpsilon() : 0.0f;
}
void trtx_normalization_layer_set_axes(TrtxLayer *l, uint32_t axes) {
    if (l) as_INormalizationLayer(l)->setAxes(axes);
}
uint32_t trtx_normalization_layer_get_axes(TrtxLayer const *l) {
    return l ? as_INormalizationLayer(l)->getAxes() : 0;
}
void trtx_normalization_layer_set_nb_groups(TrtxLayer *l, int64_t groups) {
    if (l) as_INormalizationLayer(l)->setNbGroups(groups);
}
int64_t trtx_normalization_layer_get_nb_groups(TrtxLayer const *l) {
    return l ? as_INormalizationLayer(l)->getNbGroups() : 0;
}
int32_t trtx_normalization_layer_is_v2(TrtxLayer const *l) {
    return l ? (as_INormalizationLayer(l)->isV2() ? 1 : 0) : 0;
}

/* -------------------------------------------------------------------------- */
/* ISoftMaxLayer                                                              */
/* -------------------------------------------------------------------------- */

void trtx_softmax_layer_set_axes(TrtxLayer *l, uint32_t axes) {
    if (l) as_ISoftMaxLayer(l)->setAxes(axes);
}

/* -------------------------------------------------------------------------- */
/* IGridSampleLayer                                                           */
/* -------------------------------------------------------------------------- */

void trtx_grid_sample_layer_set_interpolation_mode(TrtxLayer *l, int32_t mode) {
    if (l) as_IGridSampleLayer(l)->setInterpolationMode(
        static_cast<nvinfer1::InterpolationMode>(mode));
}
int32_t trtx_grid_sample_layer_get_interpolation_mode(TrtxLayer const *l) {
    return l ? static_cast<int32_t>(as_IGridSampleLayer(l)->getInterpolationMode()) : 0;
}
void trtx_grid_sample_layer_set_sample_mode(TrtxLayer *l, int32_t mode) {
    if (l) as_IGridSampleLayer(l)->setSampleMode(static_cast<nvinfer1::SampleMode>(mode));
}
int32_t trtx_grid_sample_layer_get_sample_mode(TrtxLayer const *l) {
    return l ? static_cast<int32_t>(as_IGridSampleLayer(l)->getSampleMode()) : 0;
}
void trtx_grid_sample_layer_set_align_corners(TrtxLayer *l, int32_t align_corners) {
    if (l) as_IGridSampleLayer(l)->setAlignCorners(align_corners != 0);
}
int32_t trtx_grid_sample_layer_get_align_corners(TrtxLayer const *l) {
    return l ? (as_IGridSampleLayer(l)->getAlignCorners() ? 1 : 0) : 0;
}

/* -------------------------------------------------------------------------- */
/* ICastLayer                                                                 */
/* -------------------------------------------------------------------------- */

void trtx_cast_layer_set_to_type(TrtxLayer *l, int32_t to_type) {
    if (l) as_ICastLayer(l)->setToType(static_cast<nvinfer1::DataType>(to_type));
}
int32_t trtx_cast_layer_get_to_type(TrtxLayer const *l) {
    return l ? static_cast<int32_t>(as_ICastLayer(l)->getToType()) : 0;
}

/* -------------------------------------------------------------------------- */
/* IIteratorLayer / ILoopOutputLayer / ITripLimitLayer                        */
/* -------------------------------------------------------------------------- */

void trtx_iterator_layer_set_axis(TrtxLayer *l, int32_t axis) {
    if (l) as_IIteratorLayer(l)->setAxis(axis);
}
void trtx_iterator_layer_set_reverse(TrtxLayer *l, int32_t reverse) {
    if (l) as_IIteratorLayer(l)->setReverse(reverse != 0);
}

int32_t trtx_loop_output_layer_get_loop_output(TrtxLayer const *l) {
    return l ? static_cast<int32_t>(as_ILoopOutputLayer(l)->getLoopOutput()) : 0;
}
void trtx_loop_output_layer_set_axis(TrtxLayer *l, int32_t axis) {
    if (l) as_ILoopOutputLayer(l)->setAxis(axis);
}

int32_t trtx_trip_limit_layer_get_trip_limit(TrtxLayer const *l) {
    return l ? static_cast<int32_t>(as_ITripLimitLayer(l)->getTripLimit()) : 0;
}

/* -------------------------------------------------------------------------- */
/* IMoELayer                                                                  */
/* -------------------------------------------------------------------------- */

void trtx_moe_layer_set_gated_weights(
    TrtxLayer *l, TrtxTensor *gate, TrtxTensor *up, TrtxTensor *down, int32_t act_type) {
    if (l && gate && up && down)
        as_IMoELayer(l)->setGatedWeights(
            tensor_ref(gate), tensor_ref(up), tensor_ref(down),
            static_cast<nvinfer1::MoEActType>(act_type));
}
void trtx_moe_layer_set_gated_biases(
    TrtxLayer *l, TrtxTensor *gate, TrtxTensor *up, TrtxTensor *down) {
    if (l && gate && up && down)
        as_IMoELayer(l)->setGatedBiases(tensor_ref(gate), tensor_ref(up), tensor_ref(down));
}
void trtx_moe_layer_set_activation_type(TrtxLayer *l, int32_t act_type) {
    if (l) as_IMoELayer(l)->setActivationType(static_cast<nvinfer1::MoEActType>(act_type));
}
int32_t trtx_moe_layer_get_activation_type(TrtxLayer const *l) {
    return l ? static_cast<int32_t>(as_IMoELayer(l)->getActivationType()) : 0;
}
void trtx_moe_layer_set_quantization_static(
    TrtxLayer *l, TrtxTensor *fc_down_activation_scale, int32_t data_type) {
    if (l && fc_down_activation_scale)
        as_IMoELayer(l)->setQuantizationStatic(
            tensor_ref(fc_down_activation_scale),
            static_cast<nvinfer1::DataType>(data_type));
}
void trtx_moe_layer_set_quantization_dynamic_dbl_q(
    TrtxLayer *l, TrtxTensor *fc_down_activation_dbl_q_scale, int32_t data_type,
    TrtxDims const *block_shape, int32_t dyn_q_output_scale_type) {
    if (l && fc_down_activation_dbl_q_scale && block_shape)
        as_IMoELayer(l)->setQuantizationDynamicDblQ(
            tensor_ref(fc_down_activation_dbl_q_scale),
            static_cast<nvinfer1::DataType>(data_type), *as_dims(block_shape),
            static_cast<nvinfer1::DataType>(dyn_q_output_scale_type));
}
void trtx_moe_layer_set_quantization_to_type(TrtxLayer *l, int32_t type_) {
    if (l) as_IMoELayer(l)->setQuantizationToType(static_cast<nvinfer1::DataType>(type_));
}
int32_t trtx_moe_layer_get_quantization_to_type(TrtxLayer const *l) {
    return l ? static_cast<int32_t>(as_IMoELayer(l)->getQuantizationToType()) : 0;
}
void trtx_moe_layer_set_quantization_block_shape(TrtxLayer *l, TrtxDims const *shape) {
    if (l && shape) as_IMoELayer(l)->setQuantizationBlockShape(*as_dims(shape));
}
TrtxDims trtx_moe_layer_get_quantization_block_shape(TrtxLayer const *l) {
    return l ? to_trtx_dims(as_IMoELayer(l)->getQuantizationBlockShape()) : TrtxDims{};
}
void trtx_moe_layer_set_dyn_q_output_scale_type(TrtxLayer *l, int32_t type_) {
    if (l) as_IMoELayer(l)->setDynQOutputScaleType(static_cast<nvinfer1::DataType>(type_));
}
int32_t trtx_moe_layer_get_dyn_q_output_scale_type(TrtxLayer const *l) {
    return l ? static_cast<int32_t>(as_IMoELayer(l)->getDynQOutputScaleType()) : 0;
}
void trtx_moe_layer_set_swiglu_params(TrtxLayer *l, float limit, float alpha, float beta) {
    if (l) as_IMoELayer(l)->setSwigluParams(limit, alpha, beta);
}
void trtx_moe_layer_set_swiglu_param_limit(TrtxLayer *l, float limit) {
    if (l) as_IMoELayer(l)->setSwigluParamLimit(limit);
}
float trtx_moe_layer_get_swiglu_param_limit(TrtxLayer const *l) {
    return l ? as_IMoELayer(l)->getSwigluParamLimit() : 0.0f;
}
void trtx_moe_layer_set_swiglu_param_alpha(TrtxLayer *l, float alpha) {
    if (l) as_IMoELayer(l)->setSwigluParamAlpha(alpha);
}
float trtx_moe_layer_get_swiglu_param_alpha(TrtxLayer const *l) {
    return l ? as_IMoELayer(l)->getSwigluParamAlpha() : 0.0f;
}
void trtx_moe_layer_set_swiglu_param_beta(TrtxLayer *l, float beta) {
    if (l) as_IMoELayer(l)->setSwigluParamBeta(beta);
}
float trtx_moe_layer_get_swiglu_param_beta(TrtxLayer const *l) {
    return l ? as_IMoELayer(l)->getSwigluParamBeta() : 0.0f;
}

/* -------------------------------------------------------------------------- */
/* IAttention                                                                 */
/* -------------------------------------------------------------------------- */

int32_t trtx_attention_set_normalization_operation(TrtxAttention *a, int32_t op) {
    if (!a) return 0;
    return as_attn(a)->setNormalizationOperation(
               static_cast<nvinfer1::AttentionNormalizationOp>(op))
               ? 1 : 0;
}
int32_t trtx_attention_get_normalization_operation(TrtxAttention const *a) {
    return a ? static_cast<int32_t>(as_attn(a)->getNormalizationOperation()) : 0;
}
int32_t trtx_attention_set_mask(TrtxAttention *a, TrtxTensor *mask) {
    if (!a || !mask) return 0;
    return as_attn(a)->setMask(tensor_ref(mask)) ? 1 : 0;
}
TrtxTensor *trtx_attention_get_mask(TrtxAttention *a) {
    return a ? reinterpret_cast<TrtxTensor *>(as_attn(a)->getMask()) : nullptr;
}
int32_t trtx_attention_set_causal(TrtxAttention *a, int32_t is_causal) {
    if (!a) return 0;
    return as_attn(a)->setCausal(is_causal != 0) ? 1 : 0;
}
int32_t trtx_attention_get_causal(TrtxAttention const *a) {
    return a ? (as_attn(a)->getCausal() ? 1 : 0) : 0;
}
int32_t trtx_attention_set_decomposable(TrtxAttention *a, int32_t decomposable) {
    if (!a) return 0;
    return as_attn(a)->setDecomposable(decomposable != 0) ? 1 : 0;
}
int32_t trtx_attention_get_decomposable(TrtxAttention const *a) {
    return a ? (as_attn(a)->getDecomposable() ? 1 : 0) : 0;
}
int32_t trtx_attention_set_input(TrtxAttention *a, int32_t index, TrtxTensor *input) {
    if (!a || !input) return 0;
    return as_attn(a)->setInput(index, tensor_ref(input)) ? 1 : 0;
}
TrtxTensor *trtx_attention_get_input(TrtxAttention const *a, int32_t index) {
    return a ? reinterpret_cast<TrtxTensor *>(as_attn(a)->getInput(index)) : nullptr;
}
TrtxTensor *trtx_attention_get_output(TrtxAttention const *a, int32_t index) {
    return a ? reinterpret_cast<TrtxTensor *>(as_attn(a)->getOutput(index)) : nullptr;
}
int32_t trtx_attention_get_nb_inputs(TrtxAttention const *a) {
    return a ? as_attn(a)->getNbInputs() : 0;
}
int32_t trtx_attention_get_nb_outputs(TrtxAttention const *a) {
    return a ? as_attn(a)->getNbOutputs() : 0;
}
int32_t trtx_attention_set_name(TrtxAttention *a, char const *name) {
    if (!a || !name) return 0;
    return as_attn(a)->setName(name) ? 1 : 0;
}
char const *trtx_attention_get_name(TrtxAttention const *a) {
    return a ? as_attn(a)->getName() : nullptr;
}
int32_t trtx_attention_set_normalization_quantize_scale(TrtxAttention *a, TrtxTensor *t) {
    if (!a || !t) return 0;
    return as_attn(a)->setNormalizationQuantizeScale(tensor_ref(t)) ? 1 : 0;
}
TrtxTensor *trtx_attention_get_normalization_quantize_scale(TrtxAttention const *a) {
    return a ? reinterpret_cast<TrtxTensor *>(as_attn(a)->getNormalizationQuantizeScale())
             : nullptr;
}
int32_t trtx_attention_set_normalization_quantize_to_type(TrtxAttention *a, int32_t type_) {
    if (!a) return 0;
    return as_attn(a)->setNormalizationQuantizeToType(static_cast<nvinfer1::DataType>(type_))
               ? 1 : 0;
}
int32_t trtx_attention_get_normalization_quantize_to_type(TrtxAttention const *a) {
    return a ? static_cast<int32_t>(as_attn(a)->getNormalizationQuantizeToType()) : 0;
}
int32_t trtx_attention_set_metadata(TrtxAttention *a, char const *metadata) {
    if (!a || !metadata) return 0;
    return as_attn(a)->setMetadata(metadata) ? 1 : 0;
}
char const *trtx_attention_get_metadata(TrtxAttention const *a) {
    return a ? as_attn(a)->getMetadata() : nullptr;
}
int32_t trtx_attention_set_nb_ranks(TrtxAttention *a, int32_t nb_ranks) {
    if (!a) return 0;
    return as_attn(a)->setNbRanks(nb_ranks) ? 1 : 0;
}
int32_t trtx_attention_get_nb_ranks(TrtxAttention const *a) {
    return a ? as_attn(a)->getNbRanks() : 0;
}

/* -------------------------------------------------------------------------- */
/* ILoop                                                                      */
/* -------------------------------------------------------------------------- */

TrtxLayer *trtx_loop_add_recurrence(TrtxLoop *loop, TrtxTensor *initial_value) {
    if (!loop || !initial_value) return nullptr;
    return reinterpret_cast<TrtxLayer *>(
        as_loop(loop)->addRecurrence(tensor_ref(initial_value)));
}
TrtxLayer *trtx_loop_add_trip_limit(TrtxLoop *loop, TrtxTensor *tensor, int32_t limit) {
    if (!loop || !tensor) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_loop(loop)->addTripLimit(
        tensor_ref(tensor), static_cast<nvinfer1::TripLimit>(limit)));
}
TrtxLayer *trtx_loop_add_iterator(TrtxLoop *loop, TrtxTensor *tensor, int32_t axis, int32_t reverse) {
    if (!loop || !tensor) return nullptr;
    return reinterpret_cast<TrtxLayer *>(
        as_loop(loop)->addIterator(tensor_ref(tensor), axis, reverse != 0));
}
TrtxLayer *trtx_loop_add_loop_output(TrtxLoop *loop, TrtxTensor *tensor, int32_t output_kind, int32_t axis) {
    if (!loop || !tensor) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_loop(loop)->addLoopOutput(
        tensor_ref(tensor), static_cast<nvinfer1::LoopOutput>(output_kind), axis));
}

/* -------------------------------------------------------------------------- */
/* IIfConditional                                                             */
/* -------------------------------------------------------------------------- */

TrtxLayer *trtx_if_conditional_set_condition(TrtxIfConditional *c, TrtxTensor *condition) {
    if (!c || !condition) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_if(c)->setCondition(tensor_ref(condition)));
}
TrtxLayer *trtx_if_conditional_add_input(TrtxIfConditional *c, TrtxTensor *input) {
    if (!c || !input) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_if(c)->addInput(tensor_ref(input)));
}
TrtxLayer *trtx_if_conditional_add_output(TrtxIfConditional *c, TrtxTensor *true_output, TrtxTensor *false_output) {
    if (!c || !true_output || !false_output) return nullptr;
    return reinterpret_cast<TrtxLayer *>(
        as_if(c)->addOutput(tensor_ref(true_output), tensor_ref(false_output)));
}

/* -------------------------------------------------------------------------- */
/* INetworkDefinition                                                         */
/* -------------------------------------------------------------------------- */

TrtxTensor *trtx_network_add_input(
    TrtxNetworkDefinition *net, char const *name, int32_t data_type, TrtxDims const *dims) {
    if (!net || !name || !dims) return nullptr;
    return reinterpret_cast<TrtxTensor *>(as_net(net)->addInput(
        name, static_cast<nvinfer1::DataType>(data_type), *as_dims(dims)));
}
void trtx_network_mark_output(TrtxNetworkDefinition *net, TrtxTensor *tensor) {
    if (net && tensor) as_net(net)->markOutput(tensor_ref(tensor));
}
int32_t trtx_network_mark_debug(TrtxNetworkDefinition *net, TrtxTensor *tensor) {
    if (!net || !tensor) return 0;
    return as_net(net)->markDebug(tensor_ref(tensor)) ? 1 : 0;
}
int32_t trtx_network_is_debug_tensor(TrtxNetworkDefinition const *net, TrtxTensor const *tensor) {
    if (!net || !tensor) return 0;
    /* isDebugTensor takes ITensor const& */
    return as_net(net)->isDebugTensor(
               *reinterpret_cast<nvinfer1::ITensor const *>(tensor))
               ? 1 : 0;
}
int32_t trtx_network_get_nb_inputs(TrtxNetworkDefinition const *net) {
    return net ? as_net(net)->getNbInputs() : 0;
}
int32_t trtx_network_get_nb_outputs(TrtxNetworkDefinition const *net) {
    return net ? as_net(net)->getNbOutputs() : 0;
}
int32_t trtx_network_get_nb_layers(TrtxNetworkDefinition const *net) {
    return net ? as_net(net)->getNbLayers() : 0;
}
TrtxTensor *trtx_network_get_input(TrtxNetworkDefinition const *net, int32_t index) {
    return net ? reinterpret_cast<TrtxTensor *>(as_net(net)->getInput(index)) : nullptr;
}
TrtxTensor *trtx_network_get_output(TrtxNetworkDefinition const *net, int32_t index) {
    return net ? reinterpret_cast<TrtxTensor *>(as_net(net)->getOutput(index)) : nullptr;
}
TrtxLayer *trtx_network_get_layer(TrtxNetworkDefinition const *net, int32_t index) {
    return net ? reinterpret_cast<TrtxLayer *>(as_net(net)->getLayer(index)) : nullptr;
}

void trtx_network_set_error_recorder(TrtxNetworkDefinition *net, void *recorder) {
    if (net) as_net(net)->setErrorRecorder(static_cast<nvinfer1::IErrorRecorder *>(recorder));
}

TrtxLayer *trtx_network_add_activation(TrtxNetworkDefinition *net, TrtxTensor *input, int32_t activation_type) {
    if (!net || !input) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addActivation(
        tensor_ref(input), static_cast<nvinfer1::ActivationType>(activation_type)));
}
TrtxLayer *trtx_network_add_unary(TrtxNetworkDefinition *net, TrtxTensor *input, int32_t op) {
    if (!net || !input) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addUnary(
        tensor_ref(input), static_cast<nvinfer1::UnaryOperation>(op)));
}
TrtxLayer *trtx_network_add_identity(TrtxNetworkDefinition *net, TrtxTensor *input) {
    if (!net || !input) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addIdentity(tensor_ref(input)));
}
TrtxLayer *trtx_network_add_shape(TrtxNetworkDefinition *net, TrtxTensor *input) {
    if (!net || !input) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addShape(tensor_ref(input)));
}
TrtxLayer *trtx_network_add_cast(TrtxNetworkDefinition *net, TrtxTensor *input, int32_t to_type) {
    if (!net || !input) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addCast(
        tensor_ref(input), static_cast<nvinfer1::DataType>(to_type)));
}
TrtxLayer *trtx_network_add_element_wise(TrtxNetworkDefinition *net, TrtxTensor *a, TrtxTensor *b, int32_t op) {
    if (!net || !a || !b) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addElementWise(
        tensor_ref(a), tensor_ref(b), static_cast<nvinfer1::ElementWiseOperation>(op)));
}
TrtxLayer *trtx_network_add_pooling_nd(TrtxNetworkDefinition *net, TrtxTensor *input, int32_t pooling_type, TrtxDims const *window) {
    if (!net || !input || !window) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addPoolingNd(
        tensor_ref(input), static_cast<nvinfer1::PoolingType>(pooling_type),
        *as_dims(window)));
}
TrtxLayer *trtx_network_add_shuffle(TrtxNetworkDefinition *net, TrtxTensor *input) {
    if (!net || !input) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addShuffle(tensor_ref(input)));
}
TrtxLayer *trtx_network_add_matrix_multiply(TrtxNetworkDefinition *net, TrtxTensor *a, int32_t op0, TrtxTensor *b, int32_t op1) {
    if (!net || !a || !b) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addMatrixMultiply(
        tensor_ref(a), static_cast<nvinfer1::MatrixOperation>(op0),
        tensor_ref(b), static_cast<nvinfer1::MatrixOperation>(op1)));
}
TrtxLayer *trtx_network_add_convolution_nd(
    TrtxNetworkDefinition *net, TrtxTensor *input, int64_t nb_output_maps,
    TrtxDims const *kernel_size, TrtxWeights kernel, TrtxWeights bias) {
    if (!net || !input || !kernel_size) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addConvolutionNd(
        tensor_ref(input), nb_output_maps, *as_dims(kernel_size),
        to_weights(kernel), to_weights(bias)));
}
TrtxLayer *trtx_network_add_deconvolution_nd(
    TrtxNetworkDefinition *net, TrtxTensor *input, int64_t nb_output_maps,
    TrtxDims const *kernel_size, TrtxWeights kernel, TrtxWeights bias) {
    if (!net || !input || !kernel_size) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addDeconvolutionNd(
        tensor_ref(input), nb_output_maps, *as_dims(kernel_size),
        to_weights(kernel), to_weights(bias)));
}
TrtxLayer *trtx_network_add_concatenation(
    TrtxNetworkDefinition *net, TrtxTensor *const *inputs, int32_t nb_inputs) {
    if (!net || !inputs || nb_inputs <= 0) return nullptr;
    /* addConcatenation takes ITensor *const * */
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addConcatenation(
        reinterpret_cast<nvinfer1::ITensor *const *>(inputs), nb_inputs));
}
TrtxLayer *trtx_network_add_constant(
    TrtxNetworkDefinition *net, TrtxDims const *dims, TrtxWeights weights) {
    if (!net || !dims) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addConstant(
        *as_dims(dims), to_weights(weights)));
}
TrtxLayer *trtx_network_add_softmax(TrtxNetworkDefinition *net, TrtxTensor *input) {
    if (!net || !input) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addSoftMax(tensor_ref(input)));
}
TrtxLayer *trtx_network_add_scale(
    TrtxNetworkDefinition *net, TrtxTensor *input, int32_t mode,
    TrtxWeights shift, TrtxWeights scale, TrtxWeights power) {
    if (!net || !input) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addScale(
        tensor_ref(input), static_cast<nvinfer1::ScaleMode>(mode),
        to_weights(shift), to_weights(scale), to_weights(power)));
}
TrtxLayer *trtx_network_add_reduce(TrtxNetworkDefinition *net, TrtxTensor *input, int32_t op, uint32_t axes, int32_t keep_dims) {
    if (!net || !input) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addReduce(
        tensor_ref(input), static_cast<nvinfer1::ReduceOperation>(op),
        axes, keep_dims != 0));
}
TrtxLayer *trtx_network_add_cumulative(TrtxNetworkDefinition *net, TrtxTensor *input, TrtxTensor *axis_tensor, int32_t op, int32_t exclusive, int32_t reverse) {
    if (!net || !input || !axis_tensor) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addCumulative(
        tensor_ref(input), tensor_ref(axis_tensor),
        static_cast<nvinfer1::CumulativeOperation>(op),
        exclusive != 0, reverse != 0));
}
TrtxLayer *trtx_network_add_slice(TrtxNetworkDefinition *net, TrtxTensor *input, TrtxDims const *start, TrtxDims const *size, TrtxDims const *stride) {
    if (!net || !input || !start || !size || !stride) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addSlice(
        tensor_ref(input), *as_dims(start), *as_dims(size), *as_dims(stride)));
}
TrtxLayer *trtx_network_add_top_k(TrtxNetworkDefinition *net, TrtxTensor *input, int32_t op, int32_t k, uint32_t axes) {
    if (!net || !input) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addTopK(
        tensor_ref(input), static_cast<nvinfer1::TopKOperation>(op), k, axes));
}
TrtxLayer *trtx_network_add_resize(TrtxNetworkDefinition *net, TrtxTensor *input) {
    if (!net || !input) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addResize(tensor_ref(input)));
}
TrtxLayer *trtx_network_add_gather(TrtxNetworkDefinition *net, TrtxTensor *data, TrtxTensor *indices, int32_t axis) {
    if (!net || !data || !indices) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addGather(
        tensor_ref(data), tensor_ref(indices), axis));
}
TrtxLayer *trtx_network_add_scatter(TrtxNetworkDefinition *net, TrtxTensor *data, TrtxTensor *indices, TrtxTensor *updates, int32_t mode) {
    if (!net || !data || !indices || !updates) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addScatter(
        tensor_ref(data), tensor_ref(indices), tensor_ref(updates),
        static_cast<nvinfer1::ScatterMode>(mode)));
}
TrtxLayer *trtx_network_add_quantize(TrtxNetworkDefinition *net, TrtxTensor *input, TrtxTensor *scale, int32_t output_type) {
    if (!net || !input || !scale) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addQuantize(
        tensor_ref(input), tensor_ref(scale),
        static_cast<nvinfer1::DataType>(output_type)));
}
TrtxLayer *trtx_network_add_dequantize(TrtxNetworkDefinition *net, TrtxTensor *input, TrtxTensor *scale, int32_t output_type) {
    if (!net || !input || !scale) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addDequantize(
        tensor_ref(input), tensor_ref(scale),
        static_cast<nvinfer1::DataType>(output_type)));
}
TrtxLayer *trtx_network_add_select(TrtxNetworkDefinition *net, TrtxTensor *condition, TrtxTensor *then_input, TrtxTensor *else_input) {
    if (!net || !condition || !then_input || !else_input) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addSelect(
        tensor_ref(condition), tensor_ref(then_input), tensor_ref(else_input)));
}
TrtxLayer *trtx_network_add_padding_nd(TrtxNetworkDefinition *net, TrtxTensor *input, TrtxDims const *pre, TrtxDims const *post) {
    if (!net || !input || !pre || !post) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addPaddingNd(
        tensor_ref(input), *as_dims(pre), *as_dims(post)));
}
TrtxLayer *trtx_network_add_assertion(TrtxNetworkDefinition *net, TrtxTensor *condition, char const *message) {
    if (!net || !condition || !message) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addAssertion(tensor_ref(condition), message));
}
TrtxLoop *trtx_network_add_loop(TrtxNetworkDefinition *net) {
    return net ? reinterpret_cast<TrtxLoop *>(as_net(net)->addLoop()) : nullptr;
}
TrtxIfConditional *trtx_network_add_if_conditional(TrtxNetworkDefinition *net) {
    return net ? reinterpret_cast<TrtxIfConditional *>(as_net(net)->addIfConditional()) : nullptr;
}
TrtxAttention *trtx_network_add_attention(
    TrtxNetworkDefinition *net, TrtxTensor *query, TrtxTensor *key, TrtxTensor *value,
    int32_t norm_op, int32_t causal) {
    if (!net || !query || !key || !value) return nullptr;
    return reinterpret_cast<TrtxAttention *>(as_net(net)->addAttention(
        tensor_ref(query), tensor_ref(key), tensor_ref(value),
        static_cast<nvinfer1::AttentionNormalizationOp>(norm_op),
        causal != 0));
}
TrtxLayer *trtx_network_add_moe(TrtxNetworkDefinition *net, TrtxTensor *hidden_states, TrtxTensor *selected_experts, TrtxTensor *scores) {
    if (!net || !hidden_states || !selected_experts || !scores) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addMoE(
        tensor_ref(hidden_states), tensor_ref(selected_experts), tensor_ref(scores)));
}
TrtxLayer *trtx_network_add_dist_collective(
    TrtxNetworkDefinition *net, TrtxTensor *input, int32_t dist_op, int32_t reduce_op,
    int64_t root, int64_t const *groups, int64_t group_size) {
    if (!net || !input) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addDistCollective(
        tensor_ref(input),
        static_cast<nvinfer1::CollectiveOperation>(dist_op),
        static_cast<nvinfer1::ReduceOperation>(reduce_op),
        root, const_cast<int64_t *>(groups), group_size));
}
TrtxLayer *trtx_network_add_normalization(
    TrtxNetworkDefinition *net, TrtxTensor *input, TrtxTensor *scale, TrtxTensor *bias, uint32_t axes_mask) {
    if (!net || !input || !scale || !bias) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addNormalization(
        tensor_ref(input), tensor_ref(scale), tensor_ref(bias), axes_mask));
}
TrtxLayer *trtx_network_add_normalization_v2(
    TrtxNetworkDefinition *net, TrtxTensor *input, TrtxTensor *scale, TrtxTensor *bias, uint32_t axes_mask) {
    if (!net || !input || !scale || !bias) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addNormalizationV2(
        tensor_ref(input), tensor_ref(scale), tensor_ref(bias), axes_mask));
}
TrtxLayer *trtx_network_add_grid_sample(TrtxNetworkDefinition *net, TrtxTensor *input, TrtxTensor *grid) {
    if (!net || !input || !grid) return nullptr;
    return reinterpret_cast<TrtxLayer *>(as_net(net)->addGridSample(
        tensor_ref(input), tensor_ref(grid)));
}
void trtx_network_destroy(TrtxNetworkDefinition *net) {
    delete as_net(net);
}

/* -------------------------------------------------------------------------- */
/* IBuilder                                                                   */
/* -------------------------------------------------------------------------- */

TrtxNetworkDefinition *trtx_builder_create_network_v2(TrtxBuilder *b, uint32_t flags) {
    return b ? reinterpret_cast<TrtxNetworkDefinition *>(as_builder(b)->createNetworkV2(flags))
             : nullptr;
}
TrtxBuilderConfig *trtx_builder_create_builder_config(TrtxBuilder *b) {
    return b ? reinterpret_cast<TrtxBuilderConfig *>(as_builder(b)->createBuilderConfig())
             : nullptr;
}
TrtxHostMemory *trtx_builder_build_serialized_network(
    TrtxBuilder *b, TrtxNetworkDefinition *net, TrtxBuilderConfig *config) {
    if (!b || !net || !config) return nullptr;
    return reinterpret_cast<TrtxHostMemory *>(
        as_builder(b)->buildSerializedNetwork(*as_net(net), *as_bcfg(config)));
}
TrtxOptimizationProfile *trtx_builder_create_optimization_profile(TrtxBuilder *b) {
    return b ? reinterpret_cast<TrtxOptimizationProfile *>(
                   as_builder(b)->createOptimizationProfile())
             : nullptr;
}
void trtx_builder_set_error_recorder(TrtxBuilder *b, void *recorder) {
    if (b) as_builder(b)->setErrorRecorder(static_cast<nvinfer1::IErrorRecorder *>(recorder));
}
void trtx_builder_destroy(TrtxBuilder *b) {
    delete as_builder(b);
}

/* -------------------------------------------------------------------------- */
/* IBuilderConfig                                                             */
/* -------------------------------------------------------------------------- */

void trtx_builder_config_set_progress_monitor(TrtxBuilderConfig *c, void *progress_monitor) {
    if (c) as_bcfg(c)->setProgressMonitor(
        static_cast<nvinfer1::IProgressMonitor *>(progress_monitor));
}
void trtx_builder_config_set_memory_pool_limit(TrtxBuilderConfig *c, int32_t pool, size_t size) {
    if (c) as_bcfg(c)->setMemoryPoolLimit(static_cast<nvinfer1::MemoryPoolType>(pool), size);
}
size_t trtx_builder_config_get_memory_pool_limit(TrtxBuilderConfig const *c, int32_t pool) {
    return c ? as_bcfg(c)->getMemoryPoolLimit(static_cast<nvinfer1::MemoryPoolType>(pool)) : 0;
}
void trtx_builder_config_set_profiling_verbosity(TrtxBuilderConfig *c, int32_t verbosity) {
    if (c) as_bcfg(c)->setProfilingVerbosity(
        static_cast<nvinfer1::ProfilingVerbosity>(verbosity));
}
int32_t trtx_builder_config_get_profiling_verbosity(TrtxBuilderConfig const *c) {
    return c ? static_cast<int32_t>(as_bcfg(c)->getProfilingVerbosity()) : 0;
}
void trtx_builder_config_set_avg_timing_iterations(TrtxBuilderConfig *c, int32_t n) {
    if (c) as_bcfg(c)->setAvgTimingIterations(n);
}
int32_t trtx_builder_config_get_avg_timing_iterations(TrtxBuilderConfig const *c) {
    return c ? as_bcfg(c)->getAvgTimingIterations() : 0;
}
void trtx_builder_config_set_engine_capability(TrtxBuilderConfig *c, int32_t cap) {
    if (c) as_bcfg(c)->setEngineCapability(static_cast<nvinfer1::EngineCapability>(cap));
}
int32_t trtx_builder_config_get_engine_capability(TrtxBuilderConfig const *c) {
    return c ? static_cast<int32_t>(as_bcfg(c)->getEngineCapability()) : 0;
}
void trtx_builder_config_set_flags(TrtxBuilderConfig *c, uint32_t flags) {
    if (c) as_bcfg(c)->setFlags(flags);
}
uint32_t trtx_builder_config_get_flags(TrtxBuilderConfig const *c) {
    return c ? as_bcfg(c)->getFlags() : 0;
}
void trtx_builder_config_set_flag(TrtxBuilderConfig *c, int32_t flag) {
    if (c) as_bcfg(c)->setFlag(static_cast<nvinfer1::BuilderFlag>(flag));
}
void trtx_builder_config_clear_flag(TrtxBuilderConfig *c, int32_t flag) {
    if (c) as_bcfg(c)->clearFlag(static_cast<nvinfer1::BuilderFlag>(flag));
}
int32_t trtx_builder_config_get_flag(TrtxBuilderConfig const *c, int32_t flag) {
    return c ? (as_bcfg(c)->getFlag(static_cast<nvinfer1::BuilderFlag>(flag)) ? 1 : 0) : 0;
}
void trtx_builder_config_set_dla_core(TrtxBuilderConfig *c, int32_t dla_core) {
    if (c) as_bcfg(c)->setDLACore(dla_core);
}
int32_t trtx_builder_config_get_dla_core(TrtxBuilderConfig const *c) {
    return c ? as_bcfg(c)->getDLACore() : 0;
}
void trtx_builder_config_set_default_device_type(TrtxBuilderConfig *c, int32_t device_type) {
    if (c) as_bcfg(c)->setDefaultDeviceType(static_cast<nvinfer1::DeviceType>(device_type));
}
int32_t trtx_builder_config_get_default_device_type(TrtxBuilderConfig const *c) {
    return c ? static_cast<int32_t>(as_bcfg(c)->getDefaultDeviceType()) : 0;
}
void trtx_builder_config_reset(TrtxBuilderConfig *c) {
    if (c) as_bcfg(c)->reset();
}
int32_t trtx_builder_config_get_nb_optimization_profiles(TrtxBuilderConfig const *c) {
    return c ? as_bcfg(c)->getNbOptimizationProfiles() : 0;
}
int32_t trtx_builder_config_add_optimization_profile(
    TrtxBuilderConfig *c, TrtxOptimizationProfile *profile) {
    if (!c || !profile) return -1;
    return as_bcfg(c)->addOptimizationProfile(as(profile));
}
int32_t trtx_builder_config_set_tactic_sources(TrtxBuilderConfig *c, uint32_t sources) {
    return c ? (as_bcfg(c)->setTacticSources(sources) ? 1 : 0) : 0;
}
uint32_t trtx_builder_config_get_tactic_sources(TrtxBuilderConfig const *c) {
    return c ? as_bcfg(c)->getTacticSources() : 0;
}
void trtx_builder_config_set_preview_feature(TrtxBuilderConfig *c, int32_t feature, int32_t enable) {
    if (c) as_bcfg(c)->setPreviewFeature(
        static_cast<nvinfer1::PreviewFeature>(feature), enable != 0);
}
int32_t trtx_builder_config_get_preview_feature(TrtxBuilderConfig const *c, int32_t feature) {
    return c ? (as_bcfg(c)->getPreviewFeature(static_cast<nvinfer1::PreviewFeature>(feature))
                    ? 1
                    : 0)
             : 0;
}
void trtx_builder_config_set_builder_optimization_level(TrtxBuilderConfig *c, int32_t level) {
    if (c) as_bcfg(c)->setBuilderOptimizationLevel(level);
}
int32_t trtx_builder_config_get_builder_optimization_level(TrtxBuilderConfig *c) {
    return c ? as_bcfg(c)->getBuilderOptimizationLevel() : 0;
}
void trtx_builder_config_set_hardware_compatibility_level(TrtxBuilderConfig *c, int32_t level) {
    if (c) as_bcfg(c)->setHardwareCompatibilityLevel(
        static_cast<nvinfer1::HardwareCompatibilityLevel>(level));
}
int32_t trtx_builder_config_get_hardware_compatibility_level(TrtxBuilderConfig const *c) {
    return c ? static_cast<int32_t>(as_bcfg(c)->getHardwareCompatibilityLevel()) : 0;
}
void trtx_builder_config_set_max_aux_streams(TrtxBuilderConfig *c, int32_t n) {
    if (c) as_bcfg(c)->setMaxAuxStreams(n);
}
int32_t trtx_builder_config_get_max_aux_streams(TrtxBuilderConfig const *c) {
    return c ? as_bcfg(c)->getMaxAuxStreams() : 0;
}
void trtx_builder_config_set_runtime_platform(TrtxBuilderConfig *c, int32_t platform) {
    if (c) as_bcfg(c)->setRuntimePlatform(static_cast<nvinfer1::RuntimePlatform>(platform));
}
int32_t trtx_builder_config_get_runtime_platform(TrtxBuilderConfig const *c) {
    return c ? static_cast<int32_t>(as_bcfg(c)->getRuntimePlatform()) : 0;
}
void trtx_builder_config_set_max_nb_tactics(TrtxBuilderConfig *c, int32_t n) {
    if (c) as_bcfg(c)->setMaxNbTactics(n);
}
int32_t trtx_builder_config_get_max_nb_tactics(TrtxBuilderConfig const *c) {
    return c ? as_bcfg(c)->getMaxNbTactics() : 0;
}
int32_t trtx_builder_config_set_tiling_optimization_level(TrtxBuilderConfig *c, int32_t level) {
    return c ? (as_bcfg(c)->setTilingOptimizationLevel(
                    static_cast<nvinfer1::TilingOptimizationLevel>(level))
                    ? 1
                    : 0)
             : 0;
}
int32_t trtx_builder_config_get_tiling_optimization_level(TrtxBuilderConfig const *c) {
    return c ? static_cast<int32_t>(as_bcfg(c)->getTilingOptimizationLevel()) : 0;
}
int32_t trtx_builder_config_set_l2_limit_for_tiling(TrtxBuilderConfig *c, int64_t size) {
    return c ? (as_bcfg(c)->setL2LimitForTiling(size) ? 1 : 0) : 0;
}
int64_t trtx_builder_config_get_l2_limit_for_tiling(TrtxBuilderConfig const *c) {
    return c ? as_bcfg(c)->getL2LimitForTiling() : 0;
}
/* The ComputeCapability methods only exist in RTX TRT; the Rust wrapper
 * gates the Rust-side methods with #[cfg(not(feature = "enterprise"))], so
 * we always compile the bodies here. */
int32_t trtx_builder_config_set_nb_compute_capabilities(TrtxBuilderConfig *c, int32_t n) {
    return c ? (as_bcfg(c)->setNbComputeCapabilities(n) ? 1 : 0) : 0;
}
int32_t trtx_builder_config_get_nb_compute_capabilities(TrtxBuilderConfig const *c) {
    return c ? as_bcfg(c)->getNbComputeCapabilities() : 0;
}
int32_t trtx_builder_config_set_compute_capability(TrtxBuilderConfig *c, int32_t cc, int32_t index) {
    return c ? (as_bcfg(c)->setComputeCapability(
                    static_cast<nvinfer1::ComputeCapability>(cc), index)
                    ? 1
                    : 0)
             : 0;
}
int32_t trtx_builder_config_get_compute_capability(TrtxBuilderConfig const *c, int32_t index) {
    return c ? static_cast<int32_t>(as_bcfg(c)->getComputeCapability(index)) : 0;
}
void trtx_builder_config_destroy(TrtxBuilderConfig *c) {
    delete as_bcfg(c);
}

/* -------------------------------------------------------------------------- */
/* IRuntime                                                                   */
/* -------------------------------------------------------------------------- */

TrtxCudaEngine *trtx_runtime_deserialize_cuda_engine(
    TrtxRuntime *r, void const *blob, size_t blob_size) {
    if (!r || !blob || blob_size == 0) return nullptr;
    return reinterpret_cast<TrtxCudaEngine *>(
        as_rt(r)->deserializeCudaEngine(blob, blob_size));
}

void trtx_runtime_destroy(TrtxRuntime *r) {
    delete as_rt(r);
}

/* -------------------------------------------------------------------------- */
/* ICudaEngine                                                                */
/* -------------------------------------------------------------------------- */

char const *trtx_cuda_engine_get_name(TrtxCudaEngine const *e) {
    return e ? as_engine(e)->getName() : nullptr;
}
int32_t trtx_cuda_engine_get_nb_io_tensors(TrtxCudaEngine const *e) {
    return e ? as_engine(e)->getNbIOTensors() : 0;
}
char const *trtx_cuda_engine_get_io_tensor_name(TrtxCudaEngine const *e, int32_t index) {
    return e ? as_engine(e)->getIOTensorName(index) : nullptr;
}
TrtxDims trtx_cuda_engine_get_tensor_shape(TrtxCudaEngine const *e, char const *name) {
    if (!e || !name) return TrtxDims{};
    return to_trtx_dims(as_engine(e)->getTensorShape(name));
}
int32_t trtx_cuda_engine_get_tensor_data_type(TrtxCudaEngine const *e, char const *name) {
    if (!e || !name) return 0;
    return static_cast<int32_t>(as_engine(e)->getTensorDataType(name));
}
int32_t trtx_cuda_engine_get_nb_layers(TrtxCudaEngine const *e) {
    return e ? as_engine(e)->getNbLayers() : 0;
}
int32_t trtx_cuda_engine_get_nb_optimization_profiles(TrtxCudaEngine const *e) {
    return e ? as_engine(e)->getNbOptimizationProfiles() : 0;
}
int32_t trtx_cuda_engine_get_nb_aux_streams(TrtxCudaEngine const *e) {
    return e ? as_engine(e)->getNbAuxStreams() : 0;
}
int32_t trtx_cuda_engine_get_tensor_io_mode(TrtxCudaEngine const *e, char const *name) {
    if (!e || !name) return 0;
    return static_cast<int32_t>(as_engine(e)->getTensorIOMode(name));
}
int32_t trtx_cuda_engine_get_tensor_location(TrtxCudaEngine const *e, char const *name) {
    if (!e || !name) return 0;
    return static_cast<int32_t>(as_engine(e)->getTensorLocation(name));
}
int32_t trtx_cuda_engine_get_tensor_format(TrtxCudaEngine const *e, char const *name) {
    if (!e || !name) return 0;
    return static_cast<int32_t>(as_engine(e)->getTensorFormat(name));
}
int32_t trtx_cuda_engine_get_tensor_format_for_profile(
    TrtxCudaEngine const *e, char const *name, int32_t profile_index) {
    if (!e || !name) return 0;
    return static_cast<int32_t>(as_engine(e)->getTensorFormat(name, profile_index));
}
char const *trtx_cuda_engine_get_tensor_format_desc(TrtxCudaEngine const *e, char const *name) {
    return (e && name) ? as_engine(e)->getTensorFormatDesc(name) : nullptr;
}
char const *trtx_cuda_engine_get_tensor_format_desc_for_profile(
    TrtxCudaEngine const *e, char const *name, int32_t profile_index) {
    return (e && name) ? as_engine(e)->getTensorFormatDesc(name, profile_index) : nullptr;
}
int32_t trtx_cuda_engine_get_tensor_vectorized_dim(TrtxCudaEngine const *e, char const *name) {
    return (e && name) ? as_engine(e)->getTensorVectorizedDim(name) : 0;
}
int32_t trtx_cuda_engine_get_tensor_vectorized_dim_for_profile(
    TrtxCudaEngine const *e, char const *name, int32_t profile_index) {
    return (e && name) ? as_engine(e)->getTensorVectorizedDim(name, profile_index) : 0;
}
int32_t trtx_cuda_engine_get_tensor_bytes_per_component(TrtxCudaEngine const *e, char const *name) {
    return (e && name) ? as_engine(e)->getTensorBytesPerComponent(name) : 0;
}
int32_t trtx_cuda_engine_get_tensor_bytes_per_component_for_profile(
    TrtxCudaEngine const *e, char const *name, int32_t profile_index) {
    return (e && name) ? as_engine(e)->getTensorBytesPerComponent(name, profile_index) : 0;
}
int32_t trtx_cuda_engine_get_tensor_components_per_element(TrtxCudaEngine const *e, char const *name) {
    return (e && name) ? as_engine(e)->getTensorComponentsPerElement(name) : 0;
}
int32_t trtx_cuda_engine_get_tensor_components_per_element_for_profile(
    TrtxCudaEngine const *e, char const *name, int32_t profile_index) {
    return (e && name) ? as_engine(e)->getTensorComponentsPerElement(name, profile_index) : 0;
}
TrtxEngineInspector *trtx_cuda_engine_create_engine_inspector(TrtxCudaEngine *e) {
    return e ? reinterpret_cast<TrtxEngineInspector *>(as_engine(e)->createEngineInspector())
             : nullptr;
}
TrtxExecutionContext *trtx_cuda_engine_create_execution_context(TrtxCudaEngine *e, int32_t strategy) {
    if (!e) return nullptr;
    return reinterpret_cast<TrtxExecutionContext *>(as_engine(e)->createExecutionContext(
        static_cast<nvinfer1::ExecutionContextAllocationStrategy>(strategy)));
}
TrtxSerializationConfig *trtx_cuda_engine_create_serialization_config(TrtxCudaEngine *e) {
    return e ? reinterpret_cast<TrtxSerializationConfig *>(as_engine(e)->createSerializationConfig())
             : nullptr;
}
TrtxHostMemory *trtx_cuda_engine_serialize_with_config(
    TrtxCudaEngine const *e, TrtxSerializationConfig *config) {
    if (!e || !config) return nullptr;
    return reinterpret_cast<TrtxHostMemory *>(
        as_engine(e)->serializeWithConfig(*as(config)));
}
int32_t trtx_cuda_engine_is_shape_inference_io(TrtxCudaEngine const *e, char const *name) {
    return (e && name) ? (as_engine(e)->isShapeInferenceIO(name) ? 1 : 0) : 0;
}
void trtx_cuda_engine_destroy(TrtxCudaEngine *e) {
    delete as_engine(e);
}

/* -------------------------------------------------------------------------- */
/* IExecutionContext                                                          */
/* -------------------------------------------------------------------------- */

void trtx_execution_context_set_profiler(TrtxExecutionContext *c, void *profiler) {
    if (c) as_ctx(c)->setProfiler(static_cast<nvinfer1::IProfiler *>(profiler));
}
void trtx_execution_context_set_debug_sync(TrtxExecutionContext *c, int32_t sync) {
    if (c) as_ctx(c)->setDebugSync(sync != 0);
}
int32_t trtx_execution_context_get_debug_sync(TrtxExecutionContext const *c) {
    return c ? (as_ctx(c)->getDebugSync() ? 1 : 0) : 0;
}
void trtx_execution_context_set_name(TrtxExecutionContext *c, char const *name) {
    if (c && name) as_ctx(c)->setName(name);
}
char const *trtx_execution_context_get_name(TrtxExecutionContext const *c) {
    return c ? as_ctx(c)->getName() : nullptr;
}
void trtx_execution_context_set_device_memory(TrtxExecutionContext *c, void *memory) {
    if (c) as_ctx(c)->setDeviceMemory(memory);
}
void trtx_execution_context_set_device_memory_v2(TrtxExecutionContext *c, void *memory, int64_t size) {
    if (c) as_ctx(c)->setDeviceMemoryV2(memory, size);
}
TrtxDims trtx_execution_context_get_tensor_strides(TrtxExecutionContext const *c, char const *name) {
    if (!c || !name) return TrtxDims{};
    return to_trtx_dims(as_ctx(c)->getTensorStrides(name));
}
int32_t trtx_execution_context_get_optimization_profile(TrtxExecutionContext const *c) {
    return c ? as_ctx(c)->getOptimizationProfile() : 0;
}
int32_t trtx_execution_context_set_input_shape(TrtxExecutionContext *c, char const *name, TrtxDims const *dims) {
    if (!c || !name || !dims) return 0;
    return as_ctx(c)->setInputShape(name, *as_dims(dims)) ? 1 : 0;
}
TrtxDims trtx_execution_context_get_tensor_shape(TrtxExecutionContext const *c, char const *name) {
    if (!c || !name) return TrtxDims{};
    return to_trtx_dims(as_ctx(c)->getTensorShape(name));
}
int32_t trtx_execution_context_all_input_dimensions_specified(TrtxExecutionContext const *c) {
    return c ? (as_ctx(c)->allInputDimensionsSpecified() ? 1 : 0) : 0;
}
void trtx_execution_context_set_error_recorder(TrtxExecutionContext *c, void *recorder) {
    if (c) as_ctx(c)->setErrorRecorder(static_cast<nvinfer1::IErrorRecorder *>(recorder));
}
int32_t trtx_execution_context_set_optimization_profile_async(TrtxExecutionContext *c, int32_t profile_index, void *stream) {
    if (!c) return 0;
    return as_ctx(c)->setOptimizationProfileAsync(
               profile_index, static_cast<cudaStream_t>(stream))
               ? 1 : 0;
}
void trtx_execution_context_set_enqueue_emits_profile(TrtxExecutionContext *c, int32_t enqueue_emits_profile) {
    if (c) as_ctx(c)->setEnqueueEmitsProfile(enqueue_emits_profile != 0);
}
int32_t trtx_execution_context_get_enqueue_emits_profile(TrtxExecutionContext const *c) {
    return c ? (as_ctx(c)->getEnqueueEmitsProfile() ? 1 : 0) : 0;
}
int32_t trtx_execution_context_report_to_profiler(TrtxExecutionContext const *c) {
    return c ? (as_ctx(c)->reportToProfiler() ? 1 : 0) : 0;
}
int32_t trtx_execution_context_set_debug_listener(TrtxExecutionContext *c, void *listener) {
    if (!c) return 0;
    return as_ctx(c)->setDebugListener(static_cast<nvinfer1::IDebugListener *>(listener)) ? 1 : 0;
}
int32_t trtx_execution_context_set_tensor_debug_state(TrtxExecutionContext *c, char const *name, int32_t flag) {
    if (!c || !name) return 0;
    return as_ctx(c)->setTensorDebugState(name, flag != 0) ? 1 : 0;
}
int32_t trtx_execution_context_get_debug_state(TrtxExecutionContext const *c, char const *name) {
    return (c && name) ? (as_ctx(c)->getDebugState(name) ? 1 : 0) : 0;
}
int32_t trtx_execution_context_set_all_tensors_debug_state(TrtxExecutionContext *c, int32_t flag) {
    return c ? (as_ctx(c)->setAllTensorsDebugState(flag != 0) ? 1 : 0) : 0;
}
int32_t trtx_execution_context_set_unfused_tensors_debug_state(TrtxExecutionContext *c, int32_t flag) {
    return c ? (as_ctx(c)->setUnfusedTensorsDebugState(flag != 0) ? 1 : 0) : 0;
}
int32_t trtx_execution_context_get_unfused_tensors_debug_state(TrtxExecutionContext const *c) {
    return c ? (as_ctx(c)->getUnfusedTensorsDebugState() ? 1 : 0) : 0;
}
TrtxRuntimeConfig *trtx_execution_context_get_runtime_config(TrtxExecutionContext const *c) {
    return c ? reinterpret_cast<TrtxRuntimeConfig *>(as_ctx(c)->getRuntimeConfig()) : nullptr;
}
int32_t trtx_execution_context_set_tensor_address(TrtxExecutionContext *c, char const *name, void *data) {
    if (!c || !name) return 0;
    return as_ctx(c)->setTensorAddress(name, data) ? 1 : 0;
}
void const *trtx_execution_context_get_tensor_address(TrtxExecutionContext const *c, char const *name) {
    return (c && name) ? as_ctx(c)->getTensorAddress(name) : nullptr;
}
int32_t trtx_execution_context_set_output_tensor_address(TrtxExecutionContext *c, char const *name, void *data) {
    if (!c || !name) return 0;
    return as_ctx(c)->setOutputTensorAddress(name, data) ? 1 : 0;
}
int32_t trtx_execution_context_set_input_tensor_address(TrtxExecutionContext *c, char const *name, void const *data) {
    if (!c || !name) return 0;
    return as_ctx(c)->setInputTensorAddress(name, data) ? 1 : 0;
}
void *trtx_execution_context_get_output_tensor_address(TrtxExecutionContext const *c, char const *name) {
    return (c && name) ? as_ctx(c)->getOutputTensorAddress(name) : nullptr;
}
size_t trtx_execution_context_update_device_memory_size_for_shapes(TrtxExecutionContext *c) {
    return c ? as_ctx(c)->updateDeviceMemorySizeForShapes() : 0;
}
int32_t trtx_execution_context_set_input_consumed_event(TrtxExecutionContext *c, void *event) {
    if (!c) return 0;
    return as_ctx(c)->setInputConsumedEvent(static_cast<cudaEvent_t>(event)) ? 1 : 0;
}
void *trtx_execution_context_get_input_consumed_event(TrtxExecutionContext const *c) {
    return c ? as_ctx(c)->getInputConsumedEvent() : nullptr;
}
int64_t trtx_execution_context_get_max_output_size(TrtxExecutionContext const *c, char const *name) {
    return (c && name) ? as_ctx(c)->getMaxOutputSize(name) : 0;
}
void trtx_execution_context_set_persistent_cache_limit(TrtxExecutionContext *c, size_t size) {
    if (c) as_ctx(c)->setPersistentCacheLimit(size);
}
size_t trtx_execution_context_get_persistent_cache_limit(TrtxExecutionContext const *c) {
    return c ? as_ctx(c)->getPersistentCacheLimit() : 0;
}
int32_t trtx_execution_context_set_nvtx_verbosity(TrtxExecutionContext *c, int32_t verbosity) {
    if (!c) return 0;
    return as_ctx(c)->setNvtxVerbosity(
               static_cast<nvinfer1::ProfilingVerbosity>(verbosity))
               ? 1 : 0;
}
int32_t trtx_execution_context_get_nvtx_verbosity(TrtxExecutionContext const *c) {
    return c ? static_cast<int32_t>(as_ctx(c)->getNvtxVerbosity()) : 0;
}
void trtx_execution_context_set_aux_streams(TrtxExecutionContext *c, void *const *aux_streams, int32_t nb_streams) {
    if (c && aux_streams && nb_streams > 0)
        as_ctx(c)->setAuxStreams(
            const_cast<cudaStream_t *>(reinterpret_cast<cudaStream_t const *>(aux_streams)),
            nb_streams);
}
int32_t trtx_execution_context_enqueue_v3(TrtxExecutionContext *c, void *cuda_stream) {
    if (!c) return 0;
    return as_ctx(c)->enqueueV3(static_cast<cudaStream_t>(cuda_stream)) ? 1 : 0;
}
int32_t trtx_execution_context_set_communicator(TrtxExecutionContext *c, void *comm) {
#ifdef NV_TENSORRT_RTX
    if (!c) return 0;
    return as_ctx(c)->setCommunicator(comm) ? 1 : 0;
#else
    (void)c; (void)comm;
    return 0;
#endif
}
void trtx_execution_context_destroy(TrtxExecutionContext *c) {
    delete as_ctx(c);
}

/* -------------------------------------------------------------------------- */
/* IRefitter                                                                  */
/* -------------------------------------------------------------------------- */

int32_t trtx_refitter_set_weights(
    TrtxRefitter *r, char const *layer_name, int32_t role, TrtxWeights weights) {
    if (!r || !layer_name) return 0;
    return as_refitter(r)->setWeights(
               layer_name, static_cast<nvinfer1::WeightsRole>(role),
               to_weights(weights))
               ? 1 : 0;
}
int32_t trtx_refitter_refit_cuda_engine(TrtxRefitter *r) {
    return r ? (as_refitter(r)->refitCudaEngine() ? 1 : 0) : 0;
}
void trtx_refitter_set_error_recorder(TrtxRefitter *r, void *recorder) {
    if (r) as_refitter(r)->setErrorRecorder(
        static_cast<nvinfer1::IErrorRecorder *>(recorder));
}
void *trtx_refitter_get_error_recorder(TrtxRefitter const *r) {
    return r ? as_refitter(r)->getErrorRecorder() : nullptr;
}
int32_t trtx_refitter_set_named_weights(
    TrtxRefitter *r, char const *name, TrtxWeights weights) {
    if (!r || !name) return 0;
    return as_refitter(r)->setNamedWeights(name, to_weights(weights)) ? 1 : 0;
}
int32_t trtx_refitter_set_named_weights_with_location(
    TrtxRefitter *r, char const *name, TrtxWeights weights, int32_t location) {
    if (!r || !name) return 0;
    return as_refitter(r)->setNamedWeights(
               name, to_weights(weights),
               static_cast<nvinfer1::TensorLocation>(location))
               ? 1 : 0;
}
void *trtx_refitter_get_logger(TrtxRefitter const *r) {
    return r ? as_refitter(r)->getLogger() : nullptr;
}
int32_t trtx_refitter_set_max_threads(TrtxRefitter *r, int32_t max_threads) {
    return r ? (as_refitter(r)->setMaxThreads(max_threads) ? 1 : 0) : 0;
}
int32_t trtx_refitter_get_max_threads(TrtxRefitter const *r) {
    return r ? as_refitter(r)->getMaxThreads() : 0;
}
int32_t trtx_refitter_unset_named_weights(TrtxRefitter *r, char const *name) {
    if (!r || !name) return 0;
    return as_refitter(r)->unsetNamedWeights(name) ? 1 : 0;
}
void trtx_refitter_set_weights_validation(TrtxRefitter *r, int32_t enabled) {
    if (r) as_refitter(r)->setWeightsValidation(enabled != 0);
}
int32_t trtx_refitter_get_weights_validation(TrtxRefitter const *r) {
    return r ? (as_refitter(r)->getWeightsValidation() ? 1 : 0) : 0;
}
int32_t trtx_refitter_refit_cuda_engine_async(TrtxRefitter *r, void *cuda_stream) {
    if (!r) return 0;
    return as_refitter(r)->refitCudaEngineAsync(static_cast<cudaStream_t>(cuda_stream)) ? 1 : 0;
}
TrtxWeights trtx_refitter_get_named_weights(TrtxRefitter const *r, char const *name) {
    TrtxWeights w{0, nullptr, 0};
    if (r && name) return to_trtx_weights(as_refitter(r)->getNamedWeights(name));
    return w;
}
int32_t trtx_refitter_get_weights_location(TrtxRefitter const *r, char const *name) {
    if (!r || !name) return 0;
    return static_cast<int32_t>(as_refitter(r)->getWeightsLocation(name));
}
TrtxWeights trtx_refitter_get_weights_prototype(TrtxRefitter const *r, char const *name) {
    TrtxWeights w{0, nullptr, 0};
    if (r && name) return to_trtx_weights(as_refitter(r)->getWeightsPrototype(name));
    return w;
}
void trtx_refitter_destroy(TrtxRefitter *r) {
    delete as_refitter(r);
}

/* -------------------------------------------------------------------------- */
/* nvonnxparser::IParser                                                      */
/* -------------------------------------------------------------------------- */

int32_t trtx_onnx_parser_parse_from_file(
    TrtxOnnxParser *p, char const *path, int32_t verbosity) {
    if (!p || !path) return 0;
    return as_parser(p)->parseFromFile(path, verbosity) ? 1 : 0;
}
void trtx_onnx_parser_destroy(TrtxOnnxParser *p) {
    delete as_parser(p);
}

} // extern "C"
