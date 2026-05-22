//! Network definition for building TensorRT engines.
//!
//! [`NetworkDefinition`] holds [`trtx_sys::nvinfer1::INetworkDefinition`] (C++ [`nvinfer1::INetworkDefinition`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_network_definition.html)).
//! [`Tensor`] wraps [`trtx_sys::nvinfer1::ITensor`] (C++ [`nvinfer1::ITensor`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_tensor.html)).
//! Layer handles implement [`trtx_sys::AsLayer`] / [`trtx_sys::AsLayerTyped`] over concrete `trtx_sys::nvinfer1::I*Layer` types; C++ index: [annotated](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/annotated.html).

use crate::interfaces::RecordError;
pub use crate::tensor::Tensor;
use std::ffi::{CStr, CString};
use std::marker::PhantomData;
use std::pin::Pin;
use std::ptr::null_mut;
use trtx_sys::nvinfer1::{IConcatenationLayer, INetworkDefinition};
use trtx_sys::shim::{self as shim, TrtxDims};
use trtx_sys::InterpolationMode;
use trtx_sys::{nvinfer1, LayerType, SampleMode};
use trtx_sys::{AsLayer, AsLayerTyped};
#[cfg(feature = "v_1_4")]
use trtx_sys::{CollectiveOperation, MoEActType, ReduceOperation};
use trtx_sys::{DataType, Dims64, MatrixOperation, ScaleMode, TopKOperation};

/// Convert a slice of dimensions into the bit-compatible C shim representation.
#[inline]
fn slice_to_trtx_dims(s: &[i64]) -> TrtxDims {
    let d = Dims64::from_slice(s);
    TrtxDims {
        nb_dims: d.nbDims,
        d: d.d,
    }
}

/// Convert a TrtxDims returned by the shim into a `Vec<i64>` (matching the
/// `Dims64.d[..d.nbDims]` slicing the rest of the crate uses).
#[inline]
fn trtx_dims_to_vec(d: TrtxDims) -> Vec<i64> {
    d.d[..d.nb_dims.max(0) as usize].to_vec()
}


/// Panics if the layer or tensor was created from a different network.
macro_rules! check_network {
    ($network:ident, $this:ident) => {
        if $network.inner_as_ptr() != $this.network {
            panic!("Layer or tensor was created from different network")
        }
    };
    ($network:ident, $tensor:expr) => {
        if $network.inner_as_ptr() != $tensor.network {
            panic!("Layer or tensor was created from different network")
        }
    };
}
pub(crate) use check_network;

use crate::error::{Error, OkOrFailedSettingProperty, PropertySetAttempt, Result};
use crate::interfaces::ErrorRecorder;
use log::{debug, trace};

/// Kernel and optional bias weights for convolution and deconvolution layers.
pub struct ConvWeights<'a> {
    pub kernel_weights: &'a [u8],
    pub kernel_dtype: crate::DataType,
    pub bias_weights: Option<&'a [u8]>,
    pub bias_dtype: Option<crate::DataType>,
}

pub struct OwnedWeights {
    pub shape: Vec<i64>,
    pub data_type: DataType,
    pub values: Vec<u8>,
}

pub struct OwnedConvWeights {
    pub kernel: OwnedWeights,
    pub bias: Option<OwnedWeights>,
}

impl OwnedConvWeights {
    pub fn as_weights(&self) -> ConvWeights<'_> {
        ConvWeights {
            kernel_weights: &self.kernel.values,
            kernel_dtype: self.kernel.data_type,
            bias_weights: self.bias.as_ref().map(|b| b.values.as_slice()),
            bias_dtype: self.bias.as_ref().map(|b| b.data_type),
        }
    }
}

/// `Inner` is a concrete [`trtx_sys::nvinfer1`] `I*Layer` (all implement [`trtx_sys::AsLayer`] toward [`trtx_sys::nvinfer1::ILayer`]); C++ base [`nvinfer1::ILayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_layer.html).
pub struct Layer<'network, Inner: AsLayer> {
    pub(crate) inner: Pin<&'network mut Inner>,
    pub(crate) network: *const nvinfer1::INetworkDefinition,
}

impl<'network, Inner: AsLayerTyped> Layer<'network, Inner> {
    /// See [nvinfer1::ILayer::getType] (compile time dispatch)
    pub const fn layer_type(&self) -> LayerType {
        Inner::TYPE
    }

    pub(crate) fn new(
        network: *const nvinfer1::INetworkDefinition,
        ptr: *mut Inner,
    ) -> Result<Self> {
        unsafe {
            let ptr = ptr
                .as_mut()
                .ok_or(Error::LayerCreationFailed(Inner::TYPE))?;
            Ok(Self {
                inner: Pin::new_unchecked(ptr),
                network,
            })
        }
    }
}
impl<'network> Layer<'network, nvinfer1::ILayer> {
    /// See [nvinfer1::ILayer::getType] (dynamic dispatch)
    pub fn layer_type_dynamic(&self) -> LayerType {
        let raw =
            unsafe { trtx_sys::shim::trtx_layer_get_type(self.shim_layer_ptr_const()) };
        unsafe { std::mem::transmute::<i32, LayerType>(raw) }
    }

    /// Create a generic ILayer (of unknown type)
    pub(crate) fn new_dyn(
        network: *const nvinfer1::INetworkDefinition,
        ptr: *mut nvinfer1::ILayer,
    ) -> Result<Self> {
        unsafe {
            let ptr = ptr.as_mut().ok_or(Error::GetLayerFailed)?;
            Ok(Self {
                inner: Pin::new_unchecked(ptr),
                network,
            })
        }
    }
}

impl<'network, Inner: AsLayer> Layer<'network, Inner> {
    /// Reinterpret the (still autocxx-typed) inner pointer as the universal
    /// [`trtx_sys::shim::TrtxLayer`] opaque type. Every `nvinfer1::I*Layer`
    /// derives from `ILayer` via single inheritance, so the pointer adjustment
    /// is a no-op.
    pub(crate) fn shim_layer_ptr(&mut self) -> *mut trtx_sys::shim::TrtxLayer {
        unsafe { self.inner.as_mut().get_unchecked_mut() as *mut Inner as *mut _ }
    }

    pub(crate) fn shim_layer_ptr_const(&self) -> *const trtx_sys::shim::TrtxLayer {
        (&*self.inner) as *const Inner as *const _
    }

    /// See [nvinfer1::ILayer::setInput]
    pub fn set_input(
        &mut self,
        network: &'_ mut NetworkDefinition,
        index: i32,
        tensor: &'_ Tensor,
    ) -> Result<()> {
        check_network!(network, self);
        debug!(
            "set_input layer={} index={index} tensor={}",
            layer_dbg(network, self),
            tensor_dbg(network, tensor)
        );
        unsafe {
            trtx_sys::shim::trtx_layer_set_input(
                self.shim_layer_ptr(),
                index,
                tensor.inner as *mut trtx_sys::shim::TrtxTensor,
            )
        };
        Ok(())
    }

    /// See [nvinfer1::ILayer::getInput]
    pub fn input(&self, network: &'_ NetworkDefinition, index: i32) -> Result<Tensor<'network>> {
        check_network!(network, self);
        let tensor =
            unsafe { trtx_sys::shim::trtx_layer_get_input(self.shim_layer_ptr_const(), index) }
                as *mut nvinfer1::ITensor;
        unsafe { Tensor::new(self.network, tensor) }
    }

    #[deprecated = "use input instead"]
    pub fn get_input(
        &self,
        network: &'_ NetworkDefinition,
        index: i32,
    ) -> Result<Tensor<'network>> {
        self.input(network, index)
    }

    /// See [nvinfer1::ILayer::getOutput]
    pub fn output(&self, network: &'_ NetworkDefinition, index: i32) -> Result<Tensor<'network>> {
        check_network!(network, self);
        let tensor =
            unsafe { trtx_sys::shim::trtx_layer_get_output(self.shim_layer_ptr_const(), index) }
                as *mut nvinfer1::ITensor;
        unsafe { Tensor::new(self.network, tensor) }
    }

    #[deprecated = "use output instead"]
    pub fn get_output(
        &self,
        network: &'_ NetworkDefinition,
        index: i32,
    ) -> Result<Tensor<'network>> {
        self.output(network, index)
    }
    /// See [nvinfer1::ILayer::getNbInputs]
    pub fn num_inputs(&self, network: &'_ NetworkDefinition) -> i32 {
        check_network!(network, self);
        unsafe { trtx_sys::shim::trtx_layer_get_nb_inputs(self.shim_layer_ptr_const()) }
    }

    #[deprecated = "use num_inputs instead"]
    pub fn get_num_inputs(&self, network: &'_ NetworkDefinition) -> i32 {
        self.num_inputs(network)
    }

    /// See [nvinfer1::ILayer::getNbOutputs]
    pub fn num_outputs(&self, network: &'_ NetworkDefinition) -> i32 {
        check_network!(network, self);
        unsafe { trtx_sys::shim::trtx_layer_get_nb_outputs(self.shim_layer_ptr_const()) }
    }

    #[deprecated = "use num_outputs instead"]
    pub fn get_num_outputs(&self, network: &'_ NetworkDefinition) -> i32 {
        self.num_outputs(network)
    }

    /// See [nvinfer1::ILayer::setName]
    pub fn set_name(&mut self, network: &'_ mut NetworkDefinition, name: &str) -> Result<()> {
        check_network!(network, self);
        let name = CString::new(name)?;
        unsafe { trtx_sys::shim::trtx_layer_set_name(self.shim_layer_ptr(), name.as_ptr()) };
        Ok(())
    }

    /// See [nvinfer1::ILayer::getName]
    pub fn name(&self, network: &NetworkDefinition) -> String {
        check_network!(network, self);
        let name = unsafe { trtx_sys::shim::trtx_layer_get_name(self.shim_layer_ptr_const()) };
        if name.is_null() {
            "(unamed)".to_string()
        } else {
            unsafe { CStr::from_ptr(name).to_string_lossy().to_string() }
        }
    }
}

/// [`trtx_sys::nvinfer1::IActivationLayer`] — C++ [`nvinfer1::IActivationLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_activation_layer.html).
pub type ActivationLayer<'layer> = Layer<'layer, nvinfer1::IActivationLayer>;
/// [`trtx_sys::nvinfer1::IAssertionLayer`] — C++ [`nvinfer1::IAssertionLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_assertion_layer.html).
pub type AssertionLayer<'layer> = Layer<'layer, nvinfer1::IAssertionLayer>;
/// [`trtx_sys::nvinfer1::ICastLayer`] — C++ [`nvinfer1::ICastLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_cast_layer.html).
pub type CastLayer<'layer> = Layer<'layer, nvinfer1::ICastLayer>;
/// [`trtx_sys::nvinfer1::IConcatenationLayer`] — C++ [`nvinfer1::IConcatenationLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_concatenation_layer.html).
pub type ConcatenationLayer<'layer> = Layer<'layer, nvinfer1::IConcatenationLayer>;
/// [`trtx_sys::nvinfer1::IConstantLayer`] — C++ [`nvinfer1::IConstantLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_constant_layer.html).
pub type ConstantLayer<'layer> = Layer<'layer, nvinfer1::IConstantLayer>;
/// [`trtx_sys::nvinfer1::IConvolutionLayer`] — C++ [`nvinfer1::IConvolutionLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_convolution_layer.html).
pub type ConvolutionLayer<'layer> = Layer<'layer, nvinfer1::IConvolutionLayer>;
/// [`trtx_sys::nvinfer1::ICumulativeLayer`] — C++ [`nvinfer1::ICumulativeLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_cumulative_layer.html).
pub type CumulativeLayer<'layer> = Layer<'layer, nvinfer1::ICumulativeLayer>;
/// [`trtx_sys::nvinfer1::IDeconvolutionLayer`] — C++ [`nvinfer1::IDeconvolutionLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_deconvolution_layer.html).
pub type DeconvolutionLayer<'layer> = Layer<'layer, nvinfer1::IDeconvolutionLayer>;
/// [`trtx_sys::nvinfer1::IDequantizeLayer`] — C++ [`nvinfer1::IDequantizeLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_dequantize_layer.html).
pub type DequantizeLayer<'layer> = Layer<'layer, nvinfer1::IDequantizeLayer>;
/// [`trtx_sys::nvinfer1::IDynamicQuantizeLayer`] — C++ [`nvinfer1::IDynamicQuantizeLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_dynamic_quantize_layer.html).
pub type DynamicQuantizeLayer<'layer> = Layer<'layer, nvinfer1::IDynamicQuantizeLayer>;
/// [`trtx_sys::nvinfer1::IElementWiseLayer`] — C++ [`nvinfer1::IElementWiseLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_element_wise_layer.html).
pub type ElementWiseLayer<'layer> = Layer<'layer, nvinfer1::IElementWiseLayer>;
/// [`trtx_sys::nvinfer1::IEinsumLayer`] — C++ [`nvinfer1::IEinsumLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_einsum_layer.html).
pub type EinsumLayer<'layer> = Layer<'layer, nvinfer1::IEinsumLayer>;
/// [`trtx_sys::nvinfer1::IFillLayer`] — C++ [`nvinfer1::IFillLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_fill_layer.html).
pub type FillLayer<'layer> = Layer<'layer, nvinfer1::IFillLayer>;
/// [`trtx_sys::nvinfer1::IGatherLayer`] — C++ [`nvinfer1::IGatherLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_gather_layer.html).
pub type GatherLayer<'layer> = Layer<'layer, nvinfer1::IGatherLayer>;
/// [`trtx_sys::nvinfer1::IGridSampleLayer`] — C++ [`nvinfer1::IGridSampleLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_grid_sample_layer.html).
pub type GridSampleLayer<'layer> = Layer<'layer, nvinfer1::IGridSampleLayer>;
/// [`trtx_sys::nvinfer1::IIdentityLayer`] — C++ [`nvinfer1::IIdentityLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_identity_layer.html).
pub type IdentityLayer<'layer> = Layer<'layer, nvinfer1::IIdentityLayer>;
/// [`trtx_sys::nvinfer1::IMatrixMultiplyLayer`] — C++ [`nvinfer1::IMatrixMultiplyLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_matrix_multiply_layer.html).
pub type MatrixMultiplyLayer<'layer> = Layer<'layer, nvinfer1::IMatrixMultiplyLayer>;
/// [`trtx_sys::nvinfer1::INMSLayer`] — C++ [`nvinfer1::INMSLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_n_m_s_layer.html).
pub type NMSLayer<'layer> = Layer<'layer, nvinfer1::INMSLayer>;
/// [`trtx_sys::nvinfer1::INonZeroLayer`] — C++ [`nvinfer1::INonZeroLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_non_zero_layer.html).
pub type NonZeroLayer<'layer> = Layer<'layer, nvinfer1::INonZeroLayer>;
/// [`trtx_sys::nvinfer1::INormalizationLayer`] — C++ [`nvinfer1::INormalizationLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_normalization_layer.html).
pub type NormalizationLayer<'layer> = Layer<'layer, nvinfer1::INormalizationLayer>;
/// [`trtx_sys::nvinfer1::IPaddingLayer`] — C++ [`nvinfer1::IPaddingLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_padding_layer.html).
pub type PaddingLayer<'layer> = Layer<'layer, nvinfer1::IPaddingLayer>;
/// [`trtx_sys::nvinfer1::IParametricReLULayer`] — C++ [`nvinfer1::IParametricReLULayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_parametric_re_l_u_layer.html).
pub type ParametricReLULayer<'layer> = Layer<'layer, nvinfer1::IParametricReLULayer>;
/// [`trtx_sys::nvinfer1::IPoolingLayer`] — C++ [`nvinfer1::IPoolingLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_pooling_layer.html).
pub type PoolingLayer<'layer> = Layer<'layer, nvinfer1::IPoolingLayer>;
/// [`trtx_sys::nvinfer1::IQuantizeLayer`] — C++ [`nvinfer1::IQuantizeLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_quantize_layer.html).
pub type QuantizeLayer<'layer> = Layer<'layer, nvinfer1::IQuantizeLayer>;
/// [`trtx_sys::nvinfer1::IRaggedSoftMaxLayer`] — C++ [`nvinfer1::IRaggedSoftMaxLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_ragged_soft_max_layer.html).
pub type RaggedSoftMaxLayer<'layer> = Layer<'layer, nvinfer1::IRaggedSoftMaxLayer>;
/// [`trtx_sys::nvinfer1::IReduceLayer`] — C++ [`nvinfer1::IReduceLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_reduce_layer.html).
pub type ReduceLayer<'layer> = Layer<'layer, nvinfer1::IReduceLayer>;
/// [`trtx_sys::nvinfer1::IResizeLayer`] — C++ [`nvinfer1::IResizeLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_resize_layer.html).
pub type ResizeLayer<'layer> = Layer<'layer, nvinfer1::IResizeLayer>;
/// [`trtx_sys::nvinfer1::IRotaryEmbeddingLayer`] — C++ [`nvinfer1::IRotaryEmbeddingLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_rotary_embedding_layer.html).
pub type RotaryEmbeddingLayer<'layer> = Layer<'layer, nvinfer1::IRotaryEmbeddingLayer>;
/// [`trtx_sys::nvinfer1::IScaleLayer`] — C++ [`nvinfer1::IScaleLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_scale_layer.html).
pub type ScaleLayer<'layer> = Layer<'layer, nvinfer1::IScaleLayer>;
/// [`trtx_sys::nvinfer1::IScatterLayer`] — C++ [`nvinfer1::IScatterLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_scatter_layer.html).
pub type ScatterLayer<'layer> = Layer<'layer, nvinfer1::IScatterLayer>;
/// [`trtx_sys::nvinfer1::ISelectLayer`] — C++ [`nvinfer1::ISelectLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_select_layer.html).
pub type SelectLayer<'layer> = Layer<'layer, nvinfer1::ISelectLayer>;
/// [`trtx_sys::nvinfer1::IShapeLayer`] — C++ [`nvinfer1::IShapeLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_shape_layer.html).
pub type ShapeLayer<'layer> = Layer<'layer, nvinfer1::IShapeLayer>;
/// [`trtx_sys::nvinfer1::IShuffleLayer`] — C++ [`nvinfer1::IShuffleLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_shuffle_layer.html).
pub type ShuffleLayer<'layer> = Layer<'layer, nvinfer1::IShuffleLayer>;
/// [`trtx_sys::nvinfer1::ISliceLayer`] — C++ [`nvinfer1::ISliceLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_slice_layer.html).
pub type SliceLayer<'layer> = Layer<'layer, nvinfer1::ISliceLayer>;
/// [`trtx_sys::nvinfer1::ISoftMaxLayer`] — C++ [`nvinfer1::ISoftMaxLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_soft_max_layer.html).
pub type SoftMaxLayer<'layer> = Layer<'layer, nvinfer1::ISoftMaxLayer>;
/// [`trtx_sys::nvinfer1::ISqueezeLayer`] — C++ [`nvinfer1::ISqueezeLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_squeeze_layer.html).
pub type SqueezeLayer<'layer> = Layer<'layer, nvinfer1::ISqueezeLayer>;
/// [`trtx_sys::nvinfer1::ITopKLayer`] — C++ [`nvinfer1::ITopKLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_top_k_layer.html).
pub type TopKLayer<'layer> = Layer<'layer, nvinfer1::ITopKLayer>;
/// [`trtx_sys::nvinfer1::IUnaryLayer`] — C++ [`nvinfer1::IUnaryLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_unary_layer.html).
pub type UnaryLayer<'layer> = Layer<'layer, nvinfer1::IUnaryLayer>;
/// [`trtx_sys::nvinfer1::IUnsqueezeLayer`] — C++ [`nvinfer1::IUnsqueezeLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_unsqueeze_layer.html).
pub type UnsqueezeLayer<'layer> = Layer<'layer, nvinfer1::IUnsqueezeLayer>;
/// [`trtx_sys::nvinfer1::IReverseSequenceLayer`] — C++ [`nvinfer1::IReverseSequenceLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_reverse_sequence_layer.html).
pub type ReverseSequenceLayer<'layer> = Layer<'layer, nvinfer1::IReverseSequenceLayer>;
/// [`trtx_sys::nvinfer1::IKVCacheUpdateLayer`] — C++ [`nvinfer1::IKVCacheUpdateLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_k_v_cache_update_layer.html).
pub type KVCacheUpdateLayer<'layer> = Layer<'layer, nvinfer1::IKVCacheUpdateLayer>;
/// [`trtx_sys::nvinfer1::ILRNLayer`] — C++ [`nvinfer1::ILRNLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_l_r_n_layer.html).
pub type LrnLayer<'layer> = Layer<'layer, nvinfer1::ILRNLayer>;
/// [`trtx_sys::nvinfer1::IOneHotLayer`] — C++ [`nvinfer1::IOneHotLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_one_hot_layer.html).
pub type OneHotLayer<'layer> = Layer<'layer, nvinfer1::IOneHotLayer>;
#[cfg(feature = "v_1_4")]
/// [`trtx_sys::nvinfer1::IMoELayer`] — C++ [`nvinfer1::IMoELayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_mo_e_layer.html).
#[cfg(feature = "v_1_4")]
pub type MoELayer<'layer> = Layer<'layer, nvinfer1::IMoELayer>;
#[cfg(feature = "v_1_4")]
/// [`trtx_sys::nvinfer1::IDistCollectiveLayer`] — C++ [`nvinfer1::IDistCollectiveLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_dist_collective_layer.html).
#[cfg(feature = "v_1_4")]
pub type DistCollectiveLayer<'layer> = Layer<'layer, nvinfer1::IDistCollectiveLayer>;

// Loop and conditional boundary layers (created via Loop / IfConditional / add_attention)
/// [`trtx_sys::nvinfer1::IAttentionInputLayer`] — C++ [`nvinfer1::IAttentionInputLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_attention_input_layer.html).
pub type AttentionInputLayer<'layer> = Layer<'layer, nvinfer1::IAttentionInputLayer>;
/// [`trtx_sys::nvinfer1::IAttentionOutputLayer`] — C++ [`nvinfer1::IAttentionOutputLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_attention_output_layer.html).
pub type AttentionOutputLayer<'layer> = Layer<'layer, nvinfer1::IAttentionOutputLayer>;
/// [`trtx_sys::nvinfer1::IAttentionBoundaryLayer`] — C++ [`nvinfer1::IAttentionBoundaryLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_attention_boundary_layer.html).
pub type AttentionBoundaryLayer<'layer> = Layer<'layer, nvinfer1::IAttentionBoundaryLayer>;
/// [`trtx_sys::nvinfer1::ILoopBoundaryLayer`] — C++ [`nvinfer1::ILoopBoundaryLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_loop_boundary_layer.html).
pub type LoopBoundaryLayer<'layer> = Layer<'layer, nvinfer1::ILoopBoundaryLayer>;
/// [`trtx_sys::nvinfer1::IRecurrenceLayer`] — C++ [`nvinfer1::IRecurrenceLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_recurrence_layer.html).
pub type RecurrenceLayer<'layer> = Layer<'layer, nvinfer1::IRecurrenceLayer>;
/// [`trtx_sys::nvinfer1::ILoopOutputLayer`] — C++ [`nvinfer1::ILoopOutputLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_loop_output_layer.html).
pub type LoopOutputLayer<'layer> = Layer<'layer, nvinfer1::ILoopOutputLayer>;
/// [`trtx_sys::nvinfer1::ITripLimitLayer`] — C++ [`nvinfer1::ITripLimitLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_trip_limit_layer.html).
pub type TripLimitLayer<'layer> = Layer<'layer, nvinfer1::ITripLimitLayer>;
/// [`trtx_sys::nvinfer1::IIteratorLayer`] — C++ [`nvinfer1::IIteratorLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_iterator_layer.html).
pub type IteratorLayer<'layer> = Layer<'layer, nvinfer1::IIteratorLayer>;
/// [`trtx_sys::nvinfer1::IConditionLayer`] — C++ [`nvinfer1::IConditionLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_condition_layer.html).
pub type ConditionLayer<'layer> = Layer<'layer, nvinfer1::IConditionLayer>;
/// [`trtx_sys::nvinfer1::IIfConditionalOutputLayer`] — C++ [`nvinfer1::IIfConditionalOutputLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_if_conditional_output_layer.html).
pub type IfConditionalOutputLayer<'layer> = Layer<'layer, nvinfer1::IIfConditionalOutputLayer>;
/// [`trtx_sys::nvinfer1::IIfConditionalInputLayer`] — C++ [`nvinfer1::IIfConditionalInputLayer`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_if_conditional_input_layer.html).
pub type IfConditionalInputLayer<'layer> = Layer<'layer, nvinfer1::IIfConditionalInputLayer>;

pub type DynLayer<'layer> = Layer<'layer, nvinfer1::ILayer>;

/// Attention block (query, key, value → output). Created by [`NetworkDefinition::add_attention`].
/// Input/output layers are managed internally by TensorRT.
pub struct Attention<'network> {
    pub(crate) inner: Pin<&'network mut nvinfer1::IAttention>,
    pub(crate) network: *const nvinfer1::INetworkDefinition,
}

/// Loop construct for recurrent subgraphs. Created by [`NetworkDefinition::add_loop`].
pub struct Loop<'network> {
    pub(crate) inner: Pin<&'network mut nvinfer1::ILoop>,
    pub(crate) network: *const nvinfer1::INetworkDefinition,
}

/// If-conditional construct. Created by [`NetworkDefinition::add_if_conditional`].
pub struct IfConditional<'network> {
    pub(crate) inner: Pin<&'network mut nvinfer1::IIfConditional>,
    pub(crate) network: *const nvinfer1::INetworkDefinition,
}
impl ShuffleLayer<'_> {
    /// See [nvinfer1::IShuffleLayer::setReshapeDimensions]
    pub fn set_reshape_dimensions(
        &mut self,
        network: &mut NetworkDefinition,
        dims: &[i64],
    ) -> Result<()> {
        check_network!(network, self);
        let td = slice_to_trtx_dims(dims);
        unsafe {
            trtx_sys::shim::trtx_shuffle_layer_set_reshape_dimensions(self.shim_layer_ptr(), &td)
        };
        Ok(())
    }

    /// See [nvinfer1::IShuffleLayer::setFirstTranspose]
    pub fn set_first_transpose(
        &mut self,
        network: &mut NetworkDefinition,
        order: &[i32],
    ) -> Result<()> {
        check_network!(network, self);
        let mut order_arr = [0i32; 8];
        let n = order.len().min(8);
        order_arr[..n].copy_from_slice(&order[..n]);
        unsafe {
            trtx_sys::shim::trtx_shuffle_layer_set_first_transpose(
                self.shim_layer_ptr(),
                order_arr.as_ptr(),
            )
        };
        Ok(())
    }

    /// See [nvinfer1::IShuffleLayer::setSecondTranspose]
    pub fn set_second_transpose(
        &mut self,
        network: &mut NetworkDefinition,
        order: &[i32],
    ) -> Result<()> {
        check_network!(network, self);
        let mut order_arr = [0i32; 8];
        let n = order.len().min(8);
        order_arr[..n].copy_from_slice(&order[..n]);
        unsafe {
            trtx_sys::shim::trtx_shuffle_layer_set_second_transpose(
                self.shim_layer_ptr(),
                order_arr.as_ptr(),
            )
        };
        Ok(())
    }
}

impl ResizeLayer<'_> {
    // --- IResizeLayer (full) ---
    // `setInput` / `getInput` / `getOutput` / `getNbInputs` / `getNbOutputs` / name accessors:
    // [`Layer::set_input`], [`Layer::get_input`], [`Layer::get_output`], etc.

    /// See [nvinfer1::IResizeLayer::setOutputDimensions]
    pub fn set_output_dimensions(&mut self, network: &mut NetworkDefinition, dims: &[i64]) {
        check_network!(network, self);
        let td = slice_to_trtx_dims(dims);
        unsafe {
            trtx_sys::shim::trtx_resize_layer_set_output_dimensions(self.shim_layer_ptr(), &td)
        };
    }

    /// See [nvinfer1::IResizeLayer::getOutputDimensions]
    pub fn output_dimensions(&self, network: &NetworkDefinition) -> Vec<i64> {
        check_network!(network, self);
        let d = unsafe {
            trtx_sys::shim::trtx_resize_layer_get_output_dimensions(self.shim_layer_ptr_const())
        };
        trtx_dims_to_vec(d)
    }

    /// See [nvinfer1::IResizeLayer::setScales]
    pub fn set_scales(&mut self, network: &mut NetworkDefinition, scales: &[f32]) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_resize_layer_set_scales(
                self.shim_layer_ptr(),
                scales.as_ptr(),
                scales.len() as i32,
            );
        }
    }

    /// See [nvinfer1::IResizeLayer::getScales]
    ///
    /// Returns `None` if no scales were set or the resize layer is dynamic (per TensorRT).
    pub fn scales(&self, network: &NetworkDefinition) -> Option<Vec<f32>> {
        check_network!(network, self);
        let n = unsafe {
            trtx_sys::shim::trtx_resize_layer_get_scales(
                self.shim_layer_ptr_const(),
                0,
                std::ptr::null_mut(),
            )
        };
        if n <= 0 {
            return None;
        }
        let mut buf = vec![0.0_f32; n as usize];
        let n2 = unsafe {
            trtx_sys::shim::trtx_resize_layer_get_scales(
                self.shim_layer_ptr_const(),
                n,
                buf.as_mut_ptr(),
            )
        };
        if n2 != n {
            return None;
        }
        Some(buf)
    }

    /// See [nvinfer1::IResizeLayer::setResizeMode]
    pub fn set_resize_mode(&mut self, network: &mut NetworkDefinition, mode: trtx_sys::ResizeMode) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_resize_layer_set_resize_mode(self.shim_layer_ptr(), mode as i32)
        };
    }

    /// See [nvinfer1::IResizeLayer::getResizeMode]
    pub fn resize_mode(&self, network: &NetworkDefinition) -> trtx_sys::ResizeMode {
        check_network!(network, self);
        let raw =
            unsafe { trtx_sys::shim::trtx_resize_layer_get_resize_mode(self.shim_layer_ptr_const()) };
        unsafe { std::mem::transmute::<i32, trtx_sys::ResizeMode>(raw) }
    }

    /// See [nvinfer1::IResizeLayer::setCoordinateTransformation]
    pub fn set_coordinate_transformation(
        &mut self,
        network: &mut NetworkDefinition,
        transform: trtx_sys::ResizeCoordinateTransformation,
    ) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_resize_layer_set_coordinate_transformation(
                self.shim_layer_ptr(),
                transform as i32,
            )
        };
    }

    /// See [nvinfer1::IResizeLayer::getCoordinateTransformation]
    pub fn coordinate_transformation(
        &self,
        network: &NetworkDefinition,
    ) -> trtx_sys::ResizeCoordinateTransformation {
        check_network!(network, self);
        let raw = unsafe {
            trtx_sys::shim::trtx_resize_layer_get_coordinate_transformation(
                self.shim_layer_ptr_const(),
            )
        };
        unsafe { std::mem::transmute::<i32, trtx_sys::ResizeCoordinateTransformation>(raw) }
    }

    /// See [nvinfer1::IResizeLayer::setSelectorForSinglePixel]
    pub fn set_selector_for_single_pixel(
        &mut self,
        network: &mut NetworkDefinition,
        selector: trtx_sys::ResizeSelector,
    ) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_resize_layer_set_selector_for_single_pixel(
                self.shim_layer_ptr(),
                selector as i32,
            )
        };
    }

    /// See [nvinfer1::IResizeLayer::getSelectorForSinglePixel]
    pub fn selector_for_single_pixel(
        &self,
        network: &NetworkDefinition,
    ) -> trtx_sys::ResizeSelector {
        check_network!(network, self);
        let raw = unsafe {
            trtx_sys::shim::trtx_resize_layer_get_selector_for_single_pixel(
                self.shim_layer_ptr_const(),
            )
        };
        unsafe { std::mem::transmute::<i32, trtx_sys::ResizeSelector>(raw) }
    }

    /// See [nvinfer1::IResizeLayer::setNearestRounding]
    pub fn set_nearest_rounding(
        &mut self,
        network: &mut NetworkDefinition,
        mode: trtx_sys::ResizeRoundMode,
    ) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_resize_layer_set_nearest_rounding(
                self.shim_layer_ptr(),
                mode as i32,
            )
        };
    }

    /// See [nvinfer1::IResizeLayer::getNearestRounding]
    pub fn nearest_rounding(&self, network: &NetworkDefinition) -> trtx_sys::ResizeRoundMode {
        check_network!(network, self);
        let raw = unsafe {
            trtx_sys::shim::trtx_resize_layer_get_nearest_rounding(self.shim_layer_ptr_const())
        };
        unsafe { std::mem::transmute::<i32, trtx_sys::ResizeRoundMode>(raw) }
    }

    /// See [nvinfer1::IResizeLayer::setCubicCoeff]
    pub fn set_cubic_coeff(&mut self, network: &mut NetworkDefinition, a: f32) {
        check_network!(network, self);
        unsafe { trtx_sys::shim::trtx_resize_layer_set_cubic_coeff(self.shim_layer_ptr(), a) };
    }

    /// See [nvinfer1::IResizeLayer::getCubicCoeff]
    pub fn cubic_coeff(&self, network: &NetworkDefinition) -> f32 {
        check_network!(network, self);
        unsafe { trtx_sys::shim::trtx_resize_layer_get_cubic_coeff(self.shim_layer_ptr_const()) }
    }

    /// See [nvinfer1::IResizeLayer::setExcludeOutside]
    pub fn set_exclude_outside(&mut self, network: &mut NetworkDefinition, exclude: bool) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_resize_layer_set_exclude_outside(
                self.shim_layer_ptr(),
                exclude as i32,
            )
        };
    }

    /// See [nvinfer1::IResizeLayer::getExcludeOutside]
    pub fn exclude_outside(&self, network: &NetworkDefinition) -> bool {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_resize_layer_get_exclude_outside(self.shim_layer_ptr_const()) != 0
        }
    }
}

impl GatherLayer<'_> {
    /// See [nvinfer1::IGatherLayer::setMode]
    pub fn set_gather_mode(&mut self, network: &mut NetworkDefinition, mode: trtx_sys::GatherMode) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_gather_layer_set_mode(self.shim_layer_ptr(), mode as i32)
        };
    }
}

impl<'network> ScatterLayer<'network> {
    /// See [nvinfer1::IScatterLayer::setMode]
    pub fn set_scatter_mode(
        &mut self,
        network: &mut NetworkDefinition,
        mode: trtx_sys::ScatterMode,
    ) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_scatter_layer_set_mode(self.shim_layer_ptr(), mode as i32)
        };
    }
    /// See [nvinfer1::IScatterLayer::setAxis]
    pub fn set_axis(&mut self, network: &'_ mut NetworkDefinition, axis: i32) {
        check_network!(network, self);
        unsafe { trtx_sys::shim::trtx_scatter_layer_set_axis(self.shim_layer_ptr(), axis) };
    }
}

impl<'network> ConvolutionLayer<'network> {
    /// See [nvinfer1::IConvolutionLayer::setStrideNd]
    pub fn set_stride(&mut self, network: &mut NetworkDefinition, stride: &[i64; 2]) {
        check_network!(network, self);
        let td = slice_to_trtx_dims(stride);
        unsafe { trtx_sys::shim::trtx_convolution_layer_set_stride_nd(self.shim_layer_ptr(), &td) };
    }
    /// See [nvinfer1::IConvolutionLayer::setPaddingNd]
    pub fn set_padding(&mut self, network: &mut NetworkDefinition, padding: &[i64; 2]) {
        check_network!(network, self);
        let td = slice_to_trtx_dims(padding);
        unsafe {
            trtx_sys::shim::trtx_convolution_layer_set_padding_nd(self.shim_layer_ptr(), &td)
        };
    }
    /// See [nvinfer1::IConvolutionLayer::setDilationNd]
    pub fn set_dilation(&mut self, network: &mut NetworkDefinition, dilation: &[i64; 2]) {
        check_network!(network, self);
        let td = slice_to_trtx_dims(dilation);
        unsafe {
            trtx_sys::shim::trtx_convolution_layer_set_dilation_nd(self.shim_layer_ptr(), &td)
        };
    }
    /// See [nvinfer1::IConvolutionLayer::setNbGroups]
    pub fn set_num_groups(&mut self, network: &mut NetworkDefinition, num_groups: i64) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_convolution_layer_set_nb_groups(
                self.shim_layer_ptr(),
                num_groups,
            )
        };
    }
}

impl<'network> DeconvolutionLayer<'network> {
    /// See [nvinfer1::IDeconvolutionLayer::setStrideNd]
    pub fn set_stride(&mut self, network: &mut NetworkDefinition, stride: &[i64; 2]) -> Result<()> {
        check_network!(network, self);
        let td = slice_to_trtx_dims(stride);
        unsafe {
            trtx_sys::shim::trtx_deconvolution_layer_set_stride_nd(self.shim_layer_ptr(), &td)
        };
        Ok(())
    }

    /// Set pre-padding (trim this many elements at the start of each spatial dimension of the output).
    /// Pass [pre_h, pre_w] for 2D deconv; TensorRT applies to the spatial dimensions only.
    ///
    /// See [nvinfer1::IDeconvolutionLayer::setPrePadding]
    pub fn set_pre_padding(
        &mut self,
        network: &mut NetworkDefinition,
        padding: &[i64; 2],
    ) -> Result<()> {
        check_network!(network, self);
        let td = slice_to_trtx_dims(padding);
        unsafe {
            trtx_sys::shim::trtx_deconvolution_layer_set_pre_padding(self.shim_layer_ptr(), &td)
        };
        Ok(())
    }
    /// Set post-padding (trim this many elements at the end of each spatial dimension of the output).
    /// Pass [post_h, post_w] for 2D deconv; TensorRT applies to the spatial dimensions only.
    ///
    /// See [nvinfer1::IDeconvolutionLayer::setPostPadding]
    pub fn set_post_padding(
        &mut self,
        network: &mut NetworkDefinition,
        padding: &[i64; 2],
    ) -> Result<()> {
        check_network!(network, self);
        let td = slice_to_trtx_dims(padding);
        unsafe {
            trtx_sys::shim::trtx_deconvolution_layer_set_post_padding(self.shim_layer_ptr(), &td)
        };
        Ok(())
    }

    /// See [nvinfer1::IDeconvolutionLayer::setDilationNd]
    pub fn set_dilation(
        &mut self,
        network: &mut NetworkDefinition,
        dilation: &[i64; 2],
    ) -> Result<()> {
        check_network!(network, self);
        let td = slice_to_trtx_dims(dilation);
        unsafe {
            trtx_sys::shim::trtx_deconvolution_layer_set_dilation_nd(self.shim_layer_ptr(), &td)
        };
        Ok(())
    }

    /// See [nvinfer1::IDeconvolutionLayer::setNbGroups]
    pub fn set_num_groups(
        &mut self,
        network: &mut NetworkDefinition,
        num_groups: i64,
    ) -> Result<()> {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_deconvolution_layer_set_nb_groups(
                self.shim_layer_ptr(),
                num_groups,
            )
        };
        Ok(())
    }
}

impl<'network> PoolingLayer<'network> {
    /// See [nvinfer1::IPoolingLayer::setPoolingType]
    pub fn set_pooling_type(
        &mut self,
        network: &mut NetworkDefinition,
        pooling_type: trtx_sys::PoolingType,
    ) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_pooling_layer_set_pooling_type(
                self.shim_layer_ptr(),
                pooling_type as i32,
            )
        };
    }

    /// See [nvinfer1::IPoolingLayer::getPoolingType]
    pub fn pooling_type(&self, network: &NetworkDefinition) -> trtx_sys::PoolingType {
        check_network!(network, self);
        let raw = unsafe {
            trtx_sys::shim::trtx_pooling_layer_get_pooling_type(self.shim_layer_ptr_const())
        };
        unsafe { std::mem::transmute::<i32, trtx_sys::PoolingType>(raw) }
    }

    /// See [nvinfer1::IPoolingLayer::setBlendFactor]
    pub fn set_blend_factor(&mut self, network: &mut NetworkDefinition, blend_factor: f32) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_pooling_layer_set_blend_factor(
                self.shim_layer_ptr(),
                blend_factor,
            )
        };
    }

    /// See [nvinfer1::IPoolingLayer::getBlendFactor]
    pub fn blend_factor(&self, network: &NetworkDefinition) -> f32 {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_pooling_layer_get_blend_factor(self.shim_layer_ptr_const())
        }
    }

    /// See [nvinfer1::IPoolingLayer::setAverageCountExcludesPadding]
    pub fn set_average_count_excludes_padding(
        &mut self,
        network: &mut NetworkDefinition,
        exclusive: bool,
    ) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_pooling_layer_set_average_count_excludes_padding(
                self.shim_layer_ptr(),
                exclusive as i32,
            )
        };
    }

    /// See [nvinfer1::IPoolingLayer::getAverageCountExcludesPadding]
    pub fn average_count_excludes_padding(&self, network: &NetworkDefinition) -> bool {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_pooling_layer_get_average_count_excludes_padding(
                self.shim_layer_ptr_const(),
            ) != 0
        }
    }

    /// See [nvinfer1::IPoolingLayer::setPrePadding]
    pub fn set_pre_padding(&mut self, network: &mut NetworkDefinition, padding: &[i64]) {
        check_network!(network, self);
        let td = slice_to_trtx_dims(padding);
        unsafe { trtx_sys::shim::trtx_pooling_layer_set_pre_padding(self.shim_layer_ptr(), &td) };
    }

    /// See [nvinfer1::IPoolingLayer::getPrePadding]
    pub fn pre_padding(&self, network: &NetworkDefinition) -> Vec<i64> {
        check_network!(network, self);
        trtx_dims_to_vec(unsafe {
            trtx_sys::shim::trtx_pooling_layer_get_pre_padding(self.shim_layer_ptr_const())
        })
    }

    /// See [nvinfer1::IPoolingLayer::setPostPadding]
    pub fn set_post_padding(&mut self, network: &mut NetworkDefinition, padding: &[i64]) {
        check_network!(network, self);
        let td = slice_to_trtx_dims(padding);
        unsafe { trtx_sys::shim::trtx_pooling_layer_set_post_padding(self.shim_layer_ptr(), &td) };
    }

    /// See [nvinfer1::IPoolingLayer::getPostPadding]
    pub fn post_padding(&self, network: &NetworkDefinition) -> Vec<i64> {
        check_network!(network, self);
        trtx_dims_to_vec(unsafe {
            trtx_sys::shim::trtx_pooling_layer_get_post_padding(self.shim_layer_ptr_const())
        })
    }

    /// See [nvinfer1::IPoolingLayer::setPaddingMode]
    pub fn set_padding_mode(
        &mut self,
        network: &mut NetworkDefinition,
        padding_mode: trtx_sys::PaddingMode,
    ) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_pooling_layer_set_padding_mode(
                self.shim_layer_ptr(),
                padding_mode as i32,
            )
        };
    }

    /// See [nvinfer1::IPoolingLayer::getPaddingMode]
    pub fn padding_mode(&self, network: &NetworkDefinition) -> trtx_sys::PaddingMode {
        check_network!(network, self);
        let raw = unsafe {
            trtx_sys::shim::trtx_pooling_layer_get_padding_mode(self.shim_layer_ptr_const())
        };
        unsafe { std::mem::transmute::<i32, trtx_sys::PaddingMode>(raw) }
    }

    /// See [nvinfer1::IPoolingLayer::setWindowSizeNd]
    pub fn set_window_size_nd(&mut self, network: &mut NetworkDefinition, window_size: &[i64]) {
        check_network!(network, self);
        let td = slice_to_trtx_dims(window_size);
        unsafe {
            trtx_sys::shim::trtx_pooling_layer_set_window_size_nd(self.shim_layer_ptr(), &td)
        };
    }

    /// See [nvinfer1::IPoolingLayer::getWindowSizeNd]
    pub fn window_size_nd(&self, network: &NetworkDefinition) -> Vec<i64> {
        check_network!(network, self);
        trtx_dims_to_vec(unsafe {
            trtx_sys::shim::trtx_pooling_layer_get_window_size_nd(self.shim_layer_ptr_const())
        })
    }

    /// See [nvinfer1::IPoolingLayer::setStrideNd]
    pub fn set_stride_nd(&mut self, network: &mut NetworkDefinition, stride: &[i64]) {
        check_network!(network, self);
        let td = slice_to_trtx_dims(stride);
        unsafe { trtx_sys::shim::trtx_pooling_layer_set_stride_nd(self.shim_layer_ptr(), &td) };
    }

    /// See [nvinfer1::IPoolingLayer::getStrideNd]
    pub fn stride_nd(&self, network: &NetworkDefinition) -> Vec<i64> {
        check_network!(network, self);
        trtx_dims_to_vec(unsafe {
            trtx_sys::shim::trtx_pooling_layer_get_stride_nd(self.shim_layer_ptr_const())
        })
    }

    /// See [nvinfer1::IPoolingLayer::setPaddingNd]
    pub fn set_padding_nd(&mut self, network: &mut NetworkDefinition, padding: &[i64]) {
        check_network!(network, self);
        let td = slice_to_trtx_dims(padding);
        unsafe { trtx_sys::shim::trtx_pooling_layer_set_padding_nd(self.shim_layer_ptr(), &td) };
    }

    /// See [nvinfer1::IPoolingLayer::getPaddingNd]
    pub fn padding_nd(&self, network: &NetworkDefinition) -> Vec<i64> {
        check_network!(network, self);
        trtx_dims_to_vec(unsafe {
            trtx_sys::shim::trtx_pooling_layer_get_padding_nd(self.shim_layer_ptr_const())
        })
    }
}

impl<'network> DynamicQuantizeLayer<'network> {
    /// See [nvinfer1::IDynamicQuantizeLayer::setAxis]
    pub fn set_axis(&mut self, network: &mut NetworkDefinition, axis: i32) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_dynamic_quantize_layer_set_axis(self.shim_layer_ptr(), axis)
        };
    }

    /// See [nvinfer1::IDynamicQuantizeLayer::getAxis]
    pub fn axis(&self, network: &NetworkDefinition) -> i32 {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_dynamic_quantize_layer_get_axis(self.shim_layer_ptr_const())
        }
    }

    /// See [nvinfer1::IDynamicQuantizeLayer::setBlockShape]
    pub fn set_block_shape(&mut self, network: &mut NetworkDefinition, block_shape: &[i64]) {
        check_network!(network, self);
        let td = slice_to_trtx_dims(block_shape);
        unsafe {
            trtx_sys::shim::trtx_dynamic_quantize_layer_set_block_shape(
                self.shim_layer_ptr(),
                &td,
            )
        };
    }

    /// See [nvinfer1::IDynamicQuantizeLayer::getBlockShape]
    pub fn block_shape(&self, network: &NetworkDefinition) -> Dims64 {
        check_network!(network, self);
        let td = unsafe {
            trtx_sys::shim::trtx_dynamic_quantize_layer_get_block_shape(self.shim_layer_ptr_const())
        };
        Dims64 {
            nbDims: td.nb_dims,
            d: td.d,
        }
    }

    /// See [nvinfer1::IDynamicQuantizeLayer::setBlockSize]
    pub fn set_block_size(&mut self, network: &mut NetworkDefinition, size: i32) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_dynamic_quantize_layer_set_block_size(
                self.shim_layer_ptr(),
                size,
            )
        };
    }

    /// See [nvinfer1::IDynamicQuantizeLayer::getBlockSize]
    pub fn block_size(&self, network: &NetworkDefinition) -> i32 {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_dynamic_quantize_layer_get_block_size(self.shim_layer_ptr_const())
        }
    }

    /// See [nvinfer1::IDynamicQuantizeLayer::setToType]
    pub fn set_to_type(&mut self, network: &mut NetworkDefinition, to_type: DataType) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_dynamic_quantize_layer_set_to_type(
                self.shim_layer_ptr(),
                to_type as i32,
            )
        };
    }

    /// See [nvinfer1::IDynamicQuantizeLayer::getToType]
    pub fn to_type(&self, network: &NetworkDefinition) -> DataType {
        check_network!(network, self);
        let raw = unsafe {
            trtx_sys::shim::trtx_dynamic_quantize_layer_get_to_type(self.shim_layer_ptr_const())
        };
        unsafe { std::mem::transmute::<i32, DataType>(raw) }
    }

    /// See [nvinfer1::IDynamicQuantizeLayer::setScaleType]
    pub fn set_scale_type(&mut self, network: &mut NetworkDefinition, scale_type: DataType) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_dynamic_quantize_layer_set_scale_type(
                self.shim_layer_ptr(),
                scale_type as i32,
            )
        };
    }

    /// See [nvinfer1::IDynamicQuantizeLayer::getScaleType]
    pub fn scale_type(&self, network: &NetworkDefinition) -> DataType {
        check_network!(network, self);
        let raw = unsafe {
            trtx_sys::shim::trtx_dynamic_quantize_layer_get_scale_type(self.shim_layer_ptr_const())
        };
        unsafe { std::mem::transmute::<i32, DataType>(raw) }
    }
}

impl<'network> QuantizeLayer<'network> {
    /// See [nvinfer1::IQuantizeLayer::setAxis]
    pub fn set_axis(&mut self, network: &mut NetworkDefinition, axis: i32) {
        check_network!(network, self);
        unsafe { trtx_sys::shim::trtx_quantize_layer_set_axis(self.shim_layer_ptr(), axis) };
    }

    /// See [nvinfer1::IQuantizeLayer::getAxis]
    pub fn axis(&self, network: &NetworkDefinition) -> i32 {
        check_network!(network, self);
        unsafe { trtx_sys::shim::trtx_quantize_layer_get_axis(self.shim_layer_ptr_const()) }
    }

    /// See [nvinfer1::IQuantizeLayer::setBlockShape]
    pub fn set_block_shape(
        &mut self,
        network: &mut NetworkDefinition,
        block_shape: &[i64],
    ) -> Result<()> {
        check_network!(network, self);
        let td = slice_to_trtx_dims(block_shape);
        let ok = unsafe {
            trtx_sys::shim::trtx_quantize_layer_set_block_shape(self.shim_layer_ptr(), &td)
        };
        if ok != 0 {
            Ok(())
        } else {
            Err(Error::FailedToSetProperty(
                PropertySetAttempt::QuantizeLayerBlockShape,
            ))
        }
    }

    /// See [nvinfer1::IQuantizeLayer::getBlockShape]
    pub fn block_shape(&self, network: &NetworkDefinition) -> Dims64 {
        check_network!(network, self);
        let td = unsafe {
            trtx_sys::shim::trtx_quantize_layer_get_block_shape(self.shim_layer_ptr_const())
        };
        Dims64 {
            nbDims: td.nb_dims,
            d: td.d,
        }
    }

    /// See [nvinfer1::IQuantizeLayer::setToType]
    pub fn set_to_type(&mut self, network: &mut NetworkDefinition, to_type: DataType) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_quantize_layer_set_to_type(
                self.shim_layer_ptr(),
                to_type as i32,
            )
        };
    }

    /// See [nvinfer1::IQuantizeLayer::getToType]
    pub fn to_type(&self, network: &NetworkDefinition) -> DataType {
        check_network!(network, self);
        let raw =
            unsafe { trtx_sys::shim::trtx_quantize_layer_get_to_type(self.shim_layer_ptr_const()) };
        unsafe { std::mem::transmute::<i32, DataType>(raw) }
    }
}

impl<'network> DequantizeLayer<'network> {
    /// See [nvinfer1::IDequantizeLayer::setAxis]
    pub fn set_axis(&mut self, network: &mut NetworkDefinition, axis: i32) {
        check_network!(network, self);
        unsafe { trtx_sys::shim::trtx_dequantize_layer_set_axis(self.shim_layer_ptr(), axis) };
    }

    /// See [nvinfer1::IDequantizeLayer::getAxis]
    pub fn axis(&self, network: &NetworkDefinition) -> i32 {
        check_network!(network, self);
        unsafe { trtx_sys::shim::trtx_dequantize_layer_get_axis(self.shim_layer_ptr_const()) }
    }

    /// See [nvinfer1::IDequantizeLayer::setBlockShape]
    pub fn set_block_shape(
        &mut self,
        network: &mut NetworkDefinition,
        block_shape: &[i64],
    ) -> Result<()> {
        check_network!(network, self);
        let td = slice_to_trtx_dims(block_shape);
        let ok = unsafe {
            trtx_sys::shim::trtx_dequantize_layer_set_block_shape(self.shim_layer_ptr(), &td)
        };
        if ok != 0 {
            Ok(())
        } else {
            Err(Error::FailedToSetProperty(
                PropertySetAttempt::DequantizeLayerBlockShape,
            ))
        }
    }

    /// See [nvinfer1::IDequantizeLayer::getBlockShape]
    pub fn block_shape(&self, network: &NetworkDefinition) -> Dims64 {
        check_network!(network, self);
        let td = unsafe {
            trtx_sys::shim::trtx_dequantize_layer_get_block_shape(self.shim_layer_ptr_const())
        };
        Dims64 {
            nbDims: td.nb_dims,
            d: td.d,
        }
    }

    /// See [nvinfer1::IDequantizeLayer::setToType]
    pub fn set_to_type(&mut self, network: &mut NetworkDefinition, to_type: DataType) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_dequantize_layer_set_to_type(
                self.shim_layer_ptr(),
                to_type as i32,
            )
        };
    }

    /// See [nvinfer1::IDequantizeLayer::getToType]
    pub fn to_type(&self, network: &NetworkDefinition) -> DataType {
        check_network!(network, self);
        let raw = unsafe {
            trtx_sys::shim::trtx_dequantize_layer_get_to_type(self.shim_layer_ptr_const())
        };
        unsafe { std::mem::transmute::<i32, DataType>(raw) }
    }
}

impl ConcatenationLayer<'_> {
    /// See [nvinfer1::IConcatenationLayer::setAxis]
    pub fn set_axis(&mut self, network: &mut NetworkDefinition, axis: i32) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_concatenation_layer_set_axis(self.shim_layer_ptr(), axis)
        };
    }
}
impl NormalizationLayer<'_> {
    /// See [nvinfer1::INormalizationLayer::setEpsilon]
    pub fn set_epsilon(&mut self, network: &mut NetworkDefinition, eps: f32) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_normalization_layer_set_epsilon(self.shim_layer_ptr(), eps)
        };
    }
    /// See [nvinfer1::INormalizationLayer::getEpsilon]
    pub fn epsilon(&self, network: &NetworkDefinition) -> f32 {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_normalization_layer_get_epsilon(self.shim_layer_ptr_const())
        }
    }

    #[deprecated = "use epsilon instead"]
    pub fn get_epsilon(&self, network: &NetworkDefinition) -> f32 {
        self.epsilon(network)
    }
    /// See [nvinfer1::INormalizationLayer::setAxes]
    pub fn set_axes(&mut self, network: &mut NetworkDefinition, axes: crate::Axes) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_normalization_layer_set_axes(self.shim_layer_ptr(), axes.to_bits())
        };
    }
    /// See [nvinfer1::INormalizationLayer::getAxes]
    pub fn axes(&self, network: &NetworkDefinition) -> crate::Axes {
        check_network!(network, self);
        let bits = unsafe {
            trtx_sys::shim::trtx_normalization_layer_get_axes(self.shim_layer_ptr_const())
        };
        crate::Axes::from_bits(bits)
    }

    #[deprecated = "use axes instead"]
    pub fn get_axes(&self, network: &NetworkDefinition) -> crate::Axes {
        self.axes(network)
    }
    /// See [nvinfer1::INormalizationLayer::setNbGroups]
    pub fn set_num_groups(&mut self, network: &mut NetworkDefinition, groups: i64) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_normalization_layer_set_nb_groups(self.shim_layer_ptr(), groups)
        };
    }
    /// See [nvinfer1::INormalizationLayer::getNbGroups]
    pub fn num_groups(&self, network: &NetworkDefinition) -> i64 {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_normalization_layer_get_nb_groups(self.shim_layer_ptr_const())
        }
    }

    #[deprecated = "use num_groups instead"]
    pub fn get_num_groups(&self, network: &NetworkDefinition) -> i64 {
        self.num_groups(network)
    }

    // is removed because deprecated in TRT
    //pub fn set_compute_precision(&mut self, network: &mut NetworkDefinition, data_type: DataType) {
    //pub fn get_compute_precision(&self, network: &NetworkDefinition) -> DataType {

    pub fn is_v2(&self, network: &NetworkDefinition) -> bool {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_normalization_layer_is_v2(self.shim_layer_ptr_const()) != 0
        }
    }
}

#[cfg(feature = "v_1_4")]
impl MoELayer<'_> {
    fn tensor_shim(t: &Tensor) -> *mut trtx_sys::shim::TrtxTensor {
        t.inner as *mut trtx_sys::shim::TrtxTensor
    }

    /// See [`trtx_sys::nvinfer1::IMoELayer::setGatedWeights`].
    pub fn set_gated_weights(
        &mut self,
        network: &mut NetworkDefinition,
        fc_gate_weights: &Tensor,
        fc_up_weights: &Tensor,
        fc_down_weights: &Tensor,
        activation_type: MoEActType,
    ) -> Result<()> {
        check_network!(network, self);
        check_network!(network, fc_gate_weights);
        check_network!(network, fc_up_weights);
        check_network!(network, fc_down_weights);
        unsafe {
            trtx_sys::shim::trtx_moe_layer_set_gated_weights(
                self.shim_layer_ptr(),
                Self::tensor_shim(fc_gate_weights),
                Self::tensor_shim(fc_up_weights),
                Self::tensor_shim(fc_down_weights),
                activation_type as i32,
            )
        };
        Ok(())
    }

    /// See [`trtx_sys::nvinfer1::IMoELayer::setGatedBiases`].
    pub fn set_gated_biases(
        &mut self,
        network: &mut NetworkDefinition,
        fc_gate_biases: &Tensor,
        fc_up_biases: &Tensor,
        fc_down_biases: &Tensor,
    ) -> Result<()> {
        check_network!(network, self);
        check_network!(network, fc_gate_biases);
        check_network!(network, fc_up_biases);
        check_network!(network, fc_down_biases);
        unsafe {
            trtx_sys::shim::trtx_moe_layer_set_gated_biases(
                self.shim_layer_ptr(),
                Self::tensor_shim(fc_gate_biases),
                Self::tensor_shim(fc_up_biases),
                Self::tensor_shim(fc_down_biases),
            )
        };
        Ok(())
    }

    /// See [`trtx_sys::nvinfer1::IMoELayer::setActivationType`].
    pub fn set_activation_type(
        &mut self,
        network: &mut NetworkDefinition,
        activation_type: MoEActType,
    ) -> Result<()> {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_moe_layer_set_activation_type(
                self.shim_layer_ptr(),
                activation_type as i32,
            )
        };
        Ok(())
    }

    /// See [`trtx_sys::nvinfer1::IMoELayer::getActivationType`].
    pub fn activation_type(&self, network: &NetworkDefinition) -> MoEActType {
        check_network!(network, self);
        let raw =
            unsafe { trtx_sys::shim::trtx_moe_layer_get_activation_type(self.shim_layer_ptr_const()) };
        unsafe { std::mem::transmute::<i32, MoEActType>(raw) }
    }

    /// See [`trtx_sys::nvinfer1::IMoELayer::setQuantizationStatic`].
    pub fn set_quantization_static(
        &mut self,
        network: &mut NetworkDefinition,
        fc_down_activation_scale: &Tensor,
        data_type: DataType,
    ) -> Result<()> {
        check_network!(network, self);
        check_network!(network, fc_down_activation_scale);
        unsafe {
            trtx_sys::shim::trtx_moe_layer_set_quantization_static(
                self.shim_layer_ptr(),
                Self::tensor_shim(fc_down_activation_scale),
                data_type as i32,
            )
        };
        Ok(())
    }

    /// See [`trtx_sys::nvinfer1::IMoELayer::setQuantizationDynamicDblQ`].
    pub fn set_quantization_dynamic_dbl_q(
        &mut self,
        network: &mut NetworkDefinition,
        fc_down_activation_dbl_q_scale: &Tensor,
        data_type: DataType,
        block_shape: &[i64],
        dyn_q_output_scale_type: DataType,
    ) -> Result<()> {
        check_network!(network, self);
        check_network!(network, fc_down_activation_dbl_q_scale);
        let td = slice_to_trtx_dims(block_shape);
        unsafe {
            trtx_sys::shim::trtx_moe_layer_set_quantization_dynamic_dbl_q(
                self.shim_layer_ptr(),
                Self::tensor_shim(fc_down_activation_dbl_q_scale),
                data_type as i32,
                &td,
                dyn_q_output_scale_type as i32,
            )
        };
        Ok(())
    }

    /// See [`trtx_sys::nvinfer1::IMoELayer::setQuantizationToType`].
    pub fn set_quantization_to_type(
        &mut self,
        network: &mut NetworkDefinition,
        type_: DataType,
    ) -> Result<()> {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_moe_layer_set_quantization_to_type(
                self.shim_layer_ptr(),
                type_ as i32,
            )
        };
        Ok(())
    }

    /// See [`trtx_sys::nvinfer1::IMoELayer::getQuantizationToType`].
    pub fn quantization_to_type(&self, network: &NetworkDefinition) -> DataType {
        check_network!(network, self);
        let raw = unsafe {
            trtx_sys::shim::trtx_moe_layer_get_quantization_to_type(self.shim_layer_ptr_const())
        };
        unsafe { std::mem::transmute::<i32, DataType>(raw) }
    }

    /// See [`trtx_sys::nvinfer1::IMoELayer::setQuantizationBlockShape`].
    pub fn set_quantization_block_shape(
        &mut self,
        network: &mut NetworkDefinition,
        block_shape: &[i64],
    ) -> Result<()> {
        check_network!(network, self);
        let td = slice_to_trtx_dims(block_shape);
        unsafe {
            trtx_sys::shim::trtx_moe_layer_set_quantization_block_shape(
                self.shim_layer_ptr(),
                &td,
            )
        };
        Ok(())
    }

    /// See [`trtx_sys::nvinfer1::IMoELayer::getQuantizationBlockShape`].
    pub fn quantization_block_shape(&self, network: &NetworkDefinition) -> Vec<i64> {
        check_network!(network, self);
        trtx_dims_to_vec(unsafe {
            trtx_sys::shim::trtx_moe_layer_get_quantization_block_shape(self.shim_layer_ptr_const())
        })
    }

    /// See [`trtx_sys::nvinfer1::IMoELayer::setDynQOutputScaleType`].
    pub fn set_dyn_q_output_scale_type(
        &mut self,
        network: &mut NetworkDefinition,
        type_: DataType,
    ) -> Result<()> {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_moe_layer_set_dyn_q_output_scale_type(
                self.shim_layer_ptr(),
                type_ as i32,
            )
        };
        Ok(())
    }

    /// See [`trtx_sys::nvinfer1::IMoELayer::getDynQOutputScaleType`].
    pub fn dyn_q_output_scale_type(&self, network: &NetworkDefinition) -> DataType {
        check_network!(network, self);
        let raw = unsafe {
            trtx_sys::shim::trtx_moe_layer_get_dyn_q_output_scale_type(self.shim_layer_ptr_const())
        };
        unsafe { std::mem::transmute::<i32, DataType>(raw) }
    }

    /// See [`trtx_sys::nvinfer1::IMoELayer::setSwigluParams`].
    pub fn set_swiglu_params(
        &mut self,
        network: &mut NetworkDefinition,
        limit: f32,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_moe_layer_set_swiglu_params(
                self.shim_layer_ptr(),
                limit,
                alpha,
                beta,
            )
        };
        Ok(())
    }

    /// See [`trtx_sys::nvinfer1::IMoELayer::setSwigluParamLimit`].
    pub fn set_swiglu_param_limit(
        &mut self,
        network: &mut NetworkDefinition,
        limit: f32,
    ) -> Result<()> {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_moe_layer_set_swiglu_param_limit(self.shim_layer_ptr(), limit)
        };
        Ok(())
    }

    /// See [`trtx_sys::nvinfer1::IMoELayer::getSwigluParamLimit`].
    pub fn swiglu_param_limit(&self, network: &NetworkDefinition) -> f32 {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_moe_layer_get_swiglu_param_limit(self.shim_layer_ptr_const())
        }
    }

    /// See [`trtx_sys::nvinfer1::IMoELayer::setSwigluParamAlpha`].
    pub fn set_swiglu_param_alpha(
        &mut self,
        network: &mut NetworkDefinition,
        alpha: f32,
    ) -> Result<()> {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_moe_layer_set_swiglu_param_alpha(self.shim_layer_ptr(), alpha)
        };
        Ok(())
    }

    /// See [`trtx_sys::nvinfer1::IMoELayer::getSwigluParamAlpha`].
    pub fn swiglu_param_alpha(&self, network: &NetworkDefinition) -> f32 {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_moe_layer_get_swiglu_param_alpha(self.shim_layer_ptr_const())
        }
    }

    /// See [`trtx_sys::nvinfer1::IMoELayer::setSwigluParamBeta`].
    pub fn set_swiglu_param_beta(
        &mut self,
        network: &mut NetworkDefinition,
        beta: f32,
    ) -> Result<()> {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_moe_layer_set_swiglu_param_beta(self.shim_layer_ptr(), beta)
        };
        Ok(())
    }

    /// See [`trtx_sys::nvinfer1::IMoELayer::getSwigluParamBeta`].
    pub fn swiglu_param_beta(&self, network: &NetworkDefinition) -> f32 {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_moe_layer_get_swiglu_param_beta(self.shim_layer_ptr_const())
        }
    }
}

#[cfg(feature = "v_1_4")]
/// `IDistCollectiveLayer` adds no methods beyond [`ILayer`](trtx_sys::nvinfer1::ILayer); use [`Layer`] helpers.
impl DistCollectiveLayer<'_> {}

/// Owns a [`shim::TrtxNetworkDefinition`] and frees it on drop. Non-generic
/// wrapper keeps dropck from constraining the outer [`NetworkDefinition`]'s
/// `'builder` lifetime.
pub(crate) struct NetworkHandle(pub(crate) *mut shim::TrtxNetworkDefinition);

impl Drop for NetworkHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { shim::trtx_network_destroy(self.0) };
            self.0 = null_mut();
        }
    }
}

/// [`trtx_sys::nvinfer1::INetworkDefinition`] — C++ [`nvinfer1::INetworkDefinition`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_network_definition.html).
pub struct NetworkDefinition<'builder> {
    pub(crate) inner: NetworkHandle,
    _builder: PhantomData<&'builder trtx_sys::nvinfer1::IBuilder>,
    small_copied_weights: Vec<Vec<u8>>, // for convenience we hold pointers to scalars here
    error_recorder: Option<Pin<Box<ErrorRecorder>>>,
}

fn tensor_dbg(network: &NetworkDefinition<'_>, tensor: &Tensor<'_>) -> String {
    tensor
        .name(network)
        .unwrap_or_else(|_| "(unnamed)".to_string())
}
fn layer_dbg<Inner: AsLayer>(network: &NetworkDefinition<'_>, layer: &Layer<'_, Inner>) -> String {
    layer.name(network)
}

impl<'network> NetworkDefinition<'network> {
    pub(crate) fn from_ptr(ptr: *mut INetworkDefinition) -> Self {
        Self {
            inner: NetworkHandle(ptr as *mut shim::TrtxNetworkDefinition),
            error_recorder: None,
            _builder: Default::default(),
            small_copied_weights: Default::default(),
        }
    }

    /// Internal helper: cast the autocxx-typed pointer back into the network
    /// pointer for callers like `builder.rs` that pass it through C bridge fns.
    pub(crate) fn inner_as_mut_ptr(&mut self) -> *mut INetworkDefinition {
        self.inner.0 as *mut INetworkDefinition
    }
    pub(crate) fn inner_as_ptr(&self) -> *const INetworkDefinition {
        self.inner.0 as *const INetworkDefinition
    }

    fn shim_net_ptr(&mut self) -> *mut shim::TrtxNetworkDefinition {
        self.inner.0
    }
    fn shim_net_ptr_const(&self) -> *const shim::TrtxNetworkDefinition {
        self.inner.0 as *const _
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addInput`].
    pub fn add_input(
        &mut self,
        name: &str,
        data_type: trtx_sys::DataType,
        dims: &[i64],
    ) -> Result<Tensor<'network>> {
        debug!("add_input name={name:?} data_type={data_type:?} dims={dims:?}");
        let name_cstr = std::ffi::CString::new(name)?;
        let td = slice_to_trtx_dims(dims);
        let tensor_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_input(
                self.shim_net_ptr(),
                name_cstr.as_ptr(),
                data_type as i32,
                &td,
            )
        } as *mut nvinfer1::ITensor;
        unsafe { Tensor::new(self.inner_as_ptr(), tensor_ptr) }
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::markOutput`].
    pub fn mark_output(&mut self, tensor: &'_ Tensor) {
        check_network!(self, tensor);
        debug!("mark_input tensor={}", tensor_dbg(self, tensor));
        unsafe {
            trtx_sys::shim::trtx_network_mark_output(
                self.shim_net_ptr(),
                tensor.inner as *mut trtx_sys::shim::TrtxTensor,
            )
        };
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::markDebug`].
    /// Mark a tensor for debugging; at runtime use [`crate::ExecutionContext`] ([`trtx_sys::nvinfer1::IExecutionContext`]) — C++ [`setDebugListener`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_execution_context.html).
    pub fn mark_tensor_debug(&mut self, tensor: &'_ Tensor) -> Result<()> {
        check_network!(self, tensor);
        let success = unsafe {
            trtx_sys::shim::trtx_network_mark_debug(
                self.shim_net_ptr(),
                tensor.inner as *mut trtx_sys::shim::TrtxTensor,
            )
        };
        if success != 0 {
            Ok(())
        } else {
            Err(Error::Runtime("markDebug failed".to_string()))
        }
    }
    /// See [`trtx_sys::nvinfer1::INetworkDefinition::isDebugTensor`].
    /// See [`trtx_sys::nvinfer1::IExecutionContext`] debug APIs (C++ [docs](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_execution_context.html)).
    pub fn is_debug_tensor(&self, tensor: &'_ Tensor) -> bool {
        check_network!(self, tensor);
        unsafe {
            trtx_sys::shim::trtx_network_is_debug_tensor(
                self.shim_net_ptr_const(),
                tensor.inner as *const trtx_sys::shim::TrtxTensor,
            ) != 0
        }
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::getNbInputs`].
    pub fn nb_inputs(&self) -> i32 {
        unsafe { trtx_sys::shim::trtx_network_get_nb_inputs(self.shim_net_ptr_const()) }
    }

    #[deprecated = "use nb_inputs instead"]
    pub fn get_nb_inputs(&self) -> i32 {
        self.nb_inputs()
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::getNbOutputs`].
    pub fn nb_outputs(&self) -> i32 {
        unsafe { trtx_sys::shim::trtx_network_get_nb_outputs(self.shim_net_ptr_const()) }
    }

    #[deprecated = "use nb_outputs instead"]
    pub fn get_nb_outputs(&self) -> i32 {
        self.nb_outputs()
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::getInput`].
    pub fn input(&self, index: i32) -> Result<Tensor<'network>> {
        let tensor_ptr =
            unsafe { trtx_sys::shim::trtx_network_get_input(self.shim_net_ptr_const(), index) }
                as *mut nvinfer1::ITensor;
        if tensor_ptr.is_null() {
            return Err(Error::Runtime(format!(
                "Failed to get input at index {}",
                index
            )));
        }
        unsafe { Tensor::new(self.inner_as_ptr(), tensor_ptr) }
    }

    #[deprecated = "use input instead"]
    pub fn get_input(&self, index: i32) -> Result<Tensor<'network>> {
        self.input(index)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::getOutput`].
    pub fn output(&self, index: i32) -> Result<Tensor<'network>> {
        let tensor_ptr =
            unsafe { trtx_sys::shim::trtx_network_get_output(self.shim_net_ptr_const(), index) }
                as *mut nvinfer1::ITensor;
        if tensor_ptr.is_null() {
            return Err(Error::Runtime(format!(
                "Failed to get output at index {}",
                index
            )));
        }
        unsafe { Tensor::new(self.inner_as_ptr(), tensor_ptr) }
    }

    #[deprecated = "use output instead"]
    pub fn get_output(&self, index: i32) -> Result<Tensor<'network>> {
        self.output(index)
    }

    /// Returns an iterator over the network's input tensors.
    pub fn inputs(&self) -> NetworkInputIter<'_, 'network> {
        NetworkInputIter {
            network: self,
            index: 0,
            count: self.nb_inputs(),
        }
    }

    /// Returns an iterator over the network's output tensors.
    pub fn outputs(&self) -> NetworkOutputIter<'_, 'network> {
        NetworkOutputIter {
            network: self,
            index: 0,
            count: self.nb_outputs(),
        }
    }

    /// Number of layers in the network (for introspection/dumping).
    /// See [INetworkDefinition::getNbLayers]
    pub fn nb_layers(&self) -> i32 {
        unsafe { trtx_sys::shim::trtx_network_get_nb_layers(self.shim_net_ptr_const()) }
    }

    #[deprecated = "use nb_layers instead"]
    pub fn get_nb_layers(&self) -> i32 {
        self.nb_layers()
    }

    pub fn layer(&self, layer_index: i32) -> Result<DynLayer<'network>> {
        let layer_ptr =
            unsafe { trtx_sys::shim::trtx_network_get_layer(self.shim_net_ptr_const(), layer_index) }
                as *mut nvinfer1::ILayer;
        DynLayer::new_dyn(self.inner_as_ptr(), layer_ptr)
    }

    /// Returns an iterator over the network's layers.
    pub fn layers(&self) -> NetworkLayerIter<'_, 'network> {
        NetworkLayerIter {
            network: self,
            index: 0,
            count: self.nb_layers(),
        }
    }

    #[deprecated = "use layer instead"]
    pub fn get_layer(&self, layer_index: i32) -> Result<DynLayer<'network>> {
        self.layer(layer_index)
    }

    /// Layer name at index (for introspection/dumping). Returns "(Unnamed)" if null.
    pub fn layer_name(&self, layer_index: i32) -> Result<String> {
        Ok(self.layer(layer_index)?.name(self))
    }

    #[deprecated = "use layer_name instead"]
    pub fn get_layer_name(&self, layer_index: i32) -> Result<String> {
        self.layer_name(layer_index)
    }

    /// Layer type enum value at index (for introspection/dumping). See TensorRT LayerType.
    pub fn layer_type(&self, layer_index: i32) -> Result<LayerType> {
        Ok(self.layer(layer_index)?.layer_type_dynamic())
    }

    #[deprecated = "use layer_type instead"]
    pub fn get_layer_type(&self, layer_index: i32) -> Result<LayerType> {
        self.layer_type(layer_index)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addActivation`].
    pub fn add_activation(
        &mut self,
        input: &'_ Tensor,
        activation_type: trtx_sys::ActivationType,
    ) -> Result<ActivationLayer<'network>> {
        check_network!(self, input);
        debug!(
            "add_activation input={} activation_type={activation_type:?}",
            tensor_dbg(self, input)
        );
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_activation(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
                activation_type as i32,
            )
        } as *mut nvinfer1::IActivationLayer;
        ActivationLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addUnary`].
    pub fn add_unary(
        &mut self,
        input: &'_ Tensor,
        op: trtx_sys::UnaryOperation,
    ) -> Result<UnaryLayer<'network>> {
        check_network!(self, input);
        debug!("add_unary input={} op={op:?}", tensor_dbg(self, input));
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_unary(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
                op as i32,
            )
        } as *mut nvinfer1::IUnaryLayer;
        UnaryLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addIdentity`].
    pub fn add_identity(&mut self, input: &'_ Tensor) -> Result<IdentityLayer<'network>> {
        check_network!(self, input);
        debug!("add_identity input={}", tensor_dbg(self, input));
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_identity(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
            )
        } as *mut nvinfer1::IIdentityLayer;
        IdentityLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addShape`].
    pub fn add_shape(&mut self, input: &'_ Tensor) -> Result<ShapeLayer<'network>> {
        check_network!(self, input);
        debug!("add_shape input={}", tensor_dbg(self, input));
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_shape(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
            )
        } as *mut nvinfer1::IShapeLayer;
        ShapeLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addCast`].
    pub fn add_cast(
        &mut self,
        input: &'_ Tensor,
        to_type: trtx_sys::DataType,
    ) -> Result<CastLayer<'network>> {
        check_network!(self, input);
        debug!(
            "add_cast input={} to_type={to_type:?}",
            tensor_dbg(self, input)
        );
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_cast(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
                to_type as i32,
            )
        } as *mut nvinfer1::ICastLayer;
        CastLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addElementWise`].
    pub fn add_elementwise(
        &mut self,
        input1: &'_ Tensor,
        input2: &'_ Tensor,
        op: trtx_sys::ElementWiseOperation,
    ) -> Result<ElementWiseLayer<'network>> {
        check_network!(self, input1);
        check_network!(self, input2);
        debug!(
            "add_elementwise input1={} input2={} op={op:?}",
            tensor_dbg(self, input1),
            tensor_dbg(self, input2)
        );
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_element_wise(
                self.shim_net_ptr(),
                input1.inner as *mut trtx_sys::shim::TrtxTensor,
                input2.inner as *mut trtx_sys::shim::TrtxTensor,
                op as i32,
            )
        } as *mut nvinfer1::IElementWiseLayer;
        ElementWiseLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addPoolingNd`].
    pub fn add_pooling(
        &'_ mut self,
        input: &'_ Tensor,
        pooling_type: trtx_sys::PoolingType,
        window_size: &[i64; 2],
    ) -> Result<PoolingLayer<'network>> {
        check_network!(self, input);
        debug!(
            "add_pooling input={} pooling_type={pooling_type:?} window_size={window_size:?}",
            tensor_dbg(self, input)
        );
        let window_td = slice_to_trtx_dims(window_size);
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_pooling_nd(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
                pooling_type as i32,
                &window_td,
            )
        } as *mut nvinfer1::IPoolingLayer;
        PoolingLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addShuffle`].
    pub fn add_shuffle(&'_ mut self, input: &'_ Tensor) -> Result<ShuffleLayer<'network>> {
        check_network!(self, input);
        debug!("add_shuffle input={}", tensor_dbg(self, input));
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_shuffle(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
            )
        } as *mut nvinfer1::IShuffleLayer;
        ShuffleLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addMatrixMultiply`].
    pub fn add_matrix_multiply(
        &'_ mut self,
        input0: &'_ Tensor,
        op0: MatrixOperation,
        input1: &'_ Tensor,
        op1: MatrixOperation,
    ) -> Result<MatrixMultiplyLayer<'network>> {
        check_network!(self, input0);
        check_network!(self, input1);
        debug!(
            "add_matrix_multiply input0={} op0={op0:?} input1={} op1={op1:?}",
            tensor_dbg(self, input0),
            tensor_dbg(self, input1)
        );
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_matrix_multiply(
                self.shim_net_ptr(),
                input0.inner as *mut trtx_sys::shim::TrtxTensor,
                op0 as i32,
                input1.inner as *mut trtx_sys::shim::TrtxTensor,
                op1 as i32,
            )
        } as *mut nvinfer1::IMatrixMultiplyLayer;
        MatrixMultiplyLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// Same as [`Self::add_convolution`] but allows to set weights later (e.g. dynamic kernel and bias)
    ///
    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addConvolutionNd`].
    pub fn add_convolution_deferrred_weights(
        &'_ mut self,
        input: &'_ Tensor,
        nb_output_maps: i32,
        kernel_size: &[i32; 2],
    ) -> Result<ConvolutionLayer<'network>> {
        debug!(
            "add_convolution_deferrred_weights input={} nb_output_maps={nb_output_maps} kernel_size={kernel_size:?}",
            tensor_dbg(self, input)
        );
        let kernel_dims =
            slice_to_trtx_dims(&[kernel_size[0] as i64, kernel_size[1] as i64]);
        let empty_w = trtx_sys::shim::TrtxWeights {
            data_type: nvinfer1::DataType::kFLOAT as i32,
            values: std::ptr::null(),
            count: 0,
        };
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_convolution_nd(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
                nb_output_maps as i64,
                &kernel_dims,
                empty_w,
                empty_w,
            )
        } as *mut nvinfer1::IConvolutionLayer;
        ConvolutionLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// Same as [`Self::add_convolution`] but takes ownership of weights
    ///
    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addConvolutionNd`].
    pub fn add_convolution_owned_weights(
        &'_ mut self,
        input: &'_ Tensor,
        nb_output_maps: i32,
        kernel_size: &[i32; 2],
        weights: OwnedConvWeights,
    ) -> Result<ConvolutionLayer<'network>> {
        debug!(
            "add_convolution_owned_weights input={} nb_output_maps={nb_output_maps} kernel_size={kernel_size:?}",
            tensor_dbg(self, input)
        );
        let mut layer =
            self.add_convolution_deferrred_weights(input, nb_output_maps, kernel_size)?;
        let kernel = self
            .add_constant_owned(
                &weights.kernel.shape,
                weights.kernel.values,
                weights.kernel.data_type,
            )?
            .output(self, 0)?;
        layer.set_input(self, 1, &kernel)?;

        if let Some(bias) = weights.bias {
            let bias = self
                .add_constant_owned(&bias.shape, bias.values, bias.data_type)?
                .output(self, 0)?;
            layer.set_input(self, 2, &bias)?;
        }

        Ok(layer)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addConvolutionNd`].
    pub fn add_convolution(
        &'_ mut self,
        input: &'_ Tensor,
        nb_output_maps: i32,
        kernel_size: &[i32; 2],
        weights: &ConvWeights<'network>,
    ) -> Result<ConvolutionLayer<'network>> {
        check_network!(self, input);
        debug!(
            "add_convolution input={} nb_output_maps={nb_output_maps} kernel_size={kernel_size:?}",
            tensor_dbg(self, input)
        );
        let kernel_dtype = weights.kernel_dtype;
        let kernel_weights = weights.kernel_weights;
        let bias_weights = weights.bias_weights;
        let bias_dtype = weights.bias_dtype;
        let kernel_bpe = kernel_dtype.size_bits() / 8;
        let weight_count = (kernel_weights.len() / kernel_bpe) as i64;
        let bias_dtype_val = bias_dtype.unwrap_or(kernel_dtype);
        let bias_bpe = bias_dtype_val.size_bits() / 8;
        let bias_count = bias_weights
            .map(|b| (b.len() / bias_bpe) as i64)
            .unwrap_or(0);
        let kernel_ptr = if weight_count > 0 {
            kernel_weights.as_ptr() as *const std::ffi::c_void
        } else {
            std::ptr::null()
        };
        let bias_ptr = if bias_count > 0 {
            bias_weights
                .map(|b| b.as_ptr() as *const std::ffi::c_void)
                .unwrap_or(std::ptr::null())
        } else {
            std::ptr::null()
        };
        let kernel_dims =
            slice_to_trtx_dims(&[kernel_size[0] as i64, kernel_size[1] as i64]);
        let kernel_w = trtx_sys::shim::TrtxWeights {
            data_type: kernel_dtype as i32,
            values: kernel_ptr,
            count: weight_count,
        };
        let bias_w = trtx_sys::shim::TrtxWeights {
            data_type: bias_dtype_val as i32,
            values: bias_ptr,
            count: bias_count,
        };
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_convolution_nd(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
                nb_output_maps as i64,
                &kernel_dims,
                kernel_w,
                bias_w,
            )
        } as *mut nvinfer1::IConvolutionLayer;
        ConvolutionLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// Add a 2D deconvolution layer. Same input semantics as convolution: input 0 = activation,
    /// input 1 = kernel tensor (use set_input(1, tensor) when kernel_weights is empty),
    /// input 2 = bias tensor (use set_input(2, tensor) when bias_weights is None/empty).
    ///
    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addDeconvolutionNd`].
    pub fn add_deconvolution(
        &mut self,
        input: &'_ Tensor,
        nb_output_maps: i64,
        kernel_size: &[i64; 2],
        weights: &ConvWeights<'network>,
    ) -> Result<DeconvolutionLayer<'network>> {
        check_network!(self, input);
        debug!(
            "add_deconvolution input={} nb_output_maps={nb_output_maps} kernel_size={kernel_size:?}",
            tensor_dbg(self, input)
        );
        let kernel_dtype = weights.kernel_dtype;
        let kernel_weights = weights.kernel_weights;
        let bias_weights = weights.bias_weights;
        let bias_dtype = weights.bias_dtype;
        let kernel_bpe = kernel_dtype.size_bits() / 8;
        let weight_count = (kernel_weights.len() / kernel_bpe) as i64;
        let bias_dtype_val = bias_dtype.unwrap_or(kernel_dtype);
        let bias_bpe = bias_dtype_val.size_bits() / 8;
        let bias_count = bias_weights
            .map(|b| (b.len() / bias_bpe) as i64)
            .unwrap_or(0);
        let kernel_ptr = if weight_count > 0 {
            kernel_weights.as_ptr() as *const std::ffi::c_void
        } else {
            std::ptr::null()
        };
        let bias_ptr = if bias_count > 0 {
            bias_weights
                .map(|b| b.as_ptr() as *const std::ffi::c_void)
                .unwrap_or(std::ptr::null())
        } else {
            std::ptr::null()
        };
        let kernel_dims = slice_to_trtx_dims(&[kernel_size[0], kernel_size[1]]);
        let kernel_w = trtx_sys::shim::TrtxWeights {
            data_type: kernel_dtype as i32,
            values: kernel_ptr,
            count: weight_count,
        };
        let bias_w = trtx_sys::shim::TrtxWeights {
            data_type: bias_dtype_val as i32,
            values: bias_ptr,
            count: bias_count,
        };
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_deconvolution_nd(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
                nb_output_maps,
                &kernel_dims,
                kernel_w,
                bias_w,
            )
        } as *mut nvinfer1::IDeconvolutionLayer;
        DeconvolutionLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// Add a 2D deconvolution layer. Same input semantics as convolution: input 0 = activation,
    /// input 1 = kernel tensor (use set_input(1, tensor) when kernel_weights is empty),
    /// input 2 = bias tensor (use set_input(2, tensor) when bias_weights is None/empty).
    ///
    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addDeconvolutionNd`].
    pub fn add_deconvolution_deferred_weights(
        &mut self,
        input: &'_ Tensor,
        nb_output_maps: i64,
        kernel_size: &[i64; 2],
    ) -> Result<DeconvolutionLayer<'network>> {
        check_network!(self, input);
        debug!(
            "add_deconvolution_deferred_weights input={} nb_output_maps={nb_output_maps} kernel_size={kernel_size:?}",
            tensor_dbg(self, input)
        );
        let kernel_dims = slice_to_trtx_dims(&[kernel_size[0], kernel_size[1]]);
        let empty_w = trtx_sys::shim::TrtxWeights {
            data_type: nvinfer1::DataType::kFLOAT as i32,
            values: std::ptr::null(),
            count: 0,
        };
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_deconvolution_nd(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
                nb_output_maps,
                &kernel_dims,
                empty_w,
                empty_w,
            )
        } as *mut nvinfer1::IDeconvolutionLayer;
        DeconvolutionLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// Same as [`Self::add_deconvolution`] but takes ownership of weights
    ///
    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addDeconvolutionNd`].
    pub fn add_deconvolution_owned_weights(
        &'_ mut self,
        input: &'_ Tensor,
        nb_output_maps: i64,
        kernel_size: &[i64; 2],
        weights: OwnedConvWeights,
    ) -> Result<DeconvolutionLayer<'network>> {
        debug!(
            "add_deconvolution_owned_weights input={} nb_output_maps={nb_output_maps} kernel_size={kernel_size:?}",
            tensor_dbg(self, input)
        );
        let mut layer =
            self.add_deconvolution_deferred_weights(input, nb_output_maps, kernel_size)?;
        let kernel = self
            .add_constant_owned(
                &weights.kernel.shape,
                weights.kernel.values,
                weights.kernel.data_type,
            )?
            .output(self, 0)?;
        layer.set_input(self, 1, &kernel)?;

        if let Some(bias) = weights.bias {
            let bias = self
                .add_constant_owned(&bias.shape, bias.values, bias.data_type)?
                .output(self, 0)?;
            layer.set_input(self, 2, &bias)?;
        }

        Ok(layer)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addConcatenation`].
    pub fn add_concatenation(&self, inputs: &[&'_ Tensor]) -> Result<ConcatenationLayer<'network>> {
        for t in inputs.iter() {
            check_network!(self, t);
        }
        let input_names: Vec<String> = inputs.iter().map(|t| tensor_dbg(self, t)).collect();
        debug!("add_concatenation inputs={input_names:?}");
        let input_ptrs: Vec<*mut trtx_sys::shim::TrtxTensor> = inputs
            .iter()
            .map(|t| t.inner as *mut trtx_sys::shim::TrtxTensor)
            .collect();
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_concatenation(
                self.inner.0,
                input_ptrs.as_ptr(),
                inputs.len() as i32,
            )
        } as *mut IConcatenationLayer;
        ConcatenationLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addConstant`].
    /// Same as [`Self::add_constant`] just copying the provided weights for small weights like scalars
    pub fn add_small_constant_copied(
        &mut self,
        dims: &[i64],
        weights: &[u8],
        data_type: trtx_sys::DataType,
    ) -> Result<ConstantLayer<'network>> {
        trace!(
            "add_small_constant_copied dims={dims:?} data_type={data_type:?} weights_len={}",
            weights.len()
        );
        unsafe { self.add_constant_unsafe(dims, weights, data_type, true) }
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addConstant`].
    /// Same as [`Self::add_constant`] but takes ownership of weights
    pub fn add_constant_owned(
        &mut self,
        dims: &[i64],
        weights: Vec<u8>,
        data_type: trtx_sys::DataType,
    ) -> Result<ConstantLayer<'network>> {
        trace!(
            "add_constant_owned dims={dims:?} data_type={data_type:?} weights_len={}",
            weights.len()
        );
        let element_count: i64 = dims.iter().product();
        let expected_bytes = element_count * data_type.size_bits() as i64 / 8;
        if weights.len() as i64 != expected_bytes {
            panic!(
                "Weight size mismatch: expected {expected_bytes} bytes, got {} bytes",
                weights.len()
            );
        }
        let dims_td = slice_to_trtx_dims(dims);
        let weights_td = trtx_sys::shim::TrtxWeights {
            data_type: data_type as i32,
            values: {
                self.small_copied_weights.push(weights);
                self.small_copied_weights
                    .last()
                    .expect("can't be empty. we just pushed")
                    .as_ptr()
            } as *const std::ffi::c_void,
            count: element_count,
        };
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_constant(
                self.shim_net_ptr(),
                &dims_td,
                weights_td,
            )
        } as *mut nvinfer1::IConstantLayer;
        ConstantLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    unsafe fn add_constant_unsafe(
        &mut self,
        dims: &[i64],
        weights: &[u8],
        data_type: trtx_sys::DataType,
        copy: bool,
    ) -> Result<ConstantLayer<'network>> {
        let element_count: i64 = dims.iter().product();
        let expected_bytes = element_count * data_type.size_bits() as i64 / 8;
        if weights.len() as i64 != expected_bytes {
            panic!(
                "Weight size mismatch: expected {expected_bytes} bytes, got {} bytes",
                weights.len()
            );
        }
        let dims_td = slice_to_trtx_dims(dims);
        let weights_td = trtx_sys::shim::TrtxWeights {
            data_type: data_type as i32,
            values: if copy {
                self.small_copied_weights.push(weights.to_vec());
                self.small_copied_weights
                    .last()
                    .expect("can't be empty. we just pushed")
                    .as_ptr()
            } else {
                weights.as_ptr()
            } as *const std::ffi::c_void,
            count: element_count,
        };
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_constant(
                self.shim_net_ptr(),
                &dims_td,
                weights_td,
            )
        } as *mut nvinfer1::IConstantLayer;
        ConstantLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addConstant`].
    pub fn add_constant(
        &mut self,
        dims: &[i64],
        weights: &'network [u8],
        data_type: trtx_sys::DataType,
    ) -> Result<ConstantLayer<'network>> {
        trace!(
            "add_constant dims={dims:?} data_type={data_type:?} weights_len={}",
            weights.len()
        );
        unsafe { self.add_constant_unsafe(dims, weights, data_type, false) }
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addSoftMax`].
    pub fn add_softmax(
        &mut self,
        input: &'_ Tensor,
        axes: crate::Axes,
    ) -> Result<SoftMaxLayer<'network>> {
        check_network!(self, input);
        debug!(
            "add_softmax input={} axes={axes:?}",
            tensor_dbg(self, input)
        );
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_softmax(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
            )
        } as *mut nvinfer1::ISoftMaxLayer;
        let mut rtn = SoftMaxLayer::new(self.inner_as_ptr(), layer_ptr)?;
        unsafe {
            trtx_sys::shim::trtx_softmax_layer_set_axes(rtn.shim_layer_ptr(), axes.to_bits())
        };
        Ok(rtn)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addScale`].
    pub fn add_scale(
        &mut self,
        input: &'_ Tensor,
        mode: ScaleMode,
        shift: &[u8],
        scale: &[u8],
        power: &[u8],
    ) -> Result<ScaleLayer<'network>> {
        check_network!(self, input);
        debug!(
            "add_scale input={} mode={mode:?} shift_len={} scale_len={} power_len={}",
            tensor_dbg(self, input),
            shift.len(),
            scale.len(),
            power.len()
        );
        let weight_count = match mode {
            ScaleMode::kUNIFORM => 1i64,
            ScaleMode::kCHANNEL => {
                let input_dims = input.dimensions(self)?;
                if input_dims.len() >= 4 {
                    input_dims[1]
                } else if !input_dims.is_empty() {
                    input_dims[0]
                } else {
                    1i64
                }
            }
            ScaleMode::kELEMENTWISE => {
                let input_dims = input.dimensions(self)?;
                input_dims.iter().product::<i64>()
            }
        };

        let mk = |buf: &[u8]| trtx_sys::shim::TrtxWeights {
            data_type: nvinfer1::DataType::kFLOAT as i32,
            values: buf.as_ptr() as *const std::ffi::c_void,
            count: weight_count,
        };
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_scale(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
                mode as i32,
                mk(shift),
                mk(scale),
                mk(power),
            )
        } as *mut nvinfer1::IScaleLayer;
        ScaleLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addReduce`].
    pub fn add_reduce(
        &mut self,
        input: &'_ Tensor,
        op: trtx_sys::ReduceOperation,
        axes: crate::Axes,
        keep_dims: bool,
    ) -> Result<ReduceLayer<'network>> {
        check_network!(self, input);
        debug!(
            "add_reduce input={} op={op:?} axes={axes:?} keep_dims={keep_dims}",
            tensor_dbg(self, input)
        );
        let axes_bits = axes.to_bits();
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_reduce(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
                op as i32,
                axes_bits,
                keep_dims as i32,
            )
        } as *mut nvinfer1::IReduceLayer;
        ReduceLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addCumulative`].
    pub fn add_cumulative(
        &mut self,
        input: &'_ Tensor,
        axis: i32,
        op: trtx_sys::CumulativeOperation,
        exclusive: bool,
        reverse: bool,
    ) -> Result<CumulativeLayer<'network>> {
        check_network!(self, input);
        debug!(
            "add_cumulative input={} axis={axis} op={op:?} exclusive={exclusive} reverse={reverse}",
            tensor_dbg(self, input)
        );
        let axis_bytes = axis.to_le_bytes();
        let axis_constant =
            self.add_small_constant_copied(&[], &axis_bytes, trtx_sys::DataType::kINT32)?;
        let axis_tensor = axis_constant.output(self, 0)?;
        self.add_cumulative_with_axis_tensor(input, &axis_tensor, op, exclusive, reverse)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addCumulative`].
    pub fn add_cumulative_with_axis_tensor(
        &mut self,
        input: &'_ Tensor,
        axis_tensor: &'_ Tensor,
        op: trtx_sys::CumulativeOperation,
        exclusive: bool,
        reverse: bool,
    ) -> Result<CumulativeLayer<'network>> {
        check_network!(self, input);
        check_network!(self, axis_tensor);
        debug!(
            "add_cumulative_with_axis_tensor input={} axis_tensor={} op={op:?} exclusive={exclusive} reverse={reverse}",
            tensor_dbg(self, input),
            tensor_dbg(self, axis_tensor)
        );
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_cumulative(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
                axis_tensor.inner as *mut trtx_sys::shim::TrtxTensor,
                op as i32,
                exclusive as i32,
                reverse as i32,
            )
        } as *mut nvinfer1::ICumulativeLayer;
        CumulativeLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addSlice`].
    pub fn add_slice(
        &mut self,
        input: &'_ Tensor,
        start: &[i64],
        size: &[i64],
        stride: &[i64],
    ) -> Result<SliceLayer<'network>> {
        check_network!(self, input);
        debug!(
            "add_slice input={} start={start:?} size={size:?} stride={stride:?}",
            tensor_dbg(self, input)
        );
        if start.len() != size.len() || start.len() != stride.len() {
            return Err(Error::Runtime(
                "start, size, and stride must have the same length".to_string(),
            ));
        }
        let start_td = slice_to_trtx_dims(start);
        let size_td = slice_to_trtx_dims(size);
        let stride_td = slice_to_trtx_dims(stride);
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_slice(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
                &start_td,
                &size_td,
                &stride_td,
            )
        } as *mut nvinfer1::ISliceLayer;
        SliceLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addTopK`].
    pub fn add_topk(
        &mut self,
        input: &'_ Tensor,
        op: TopKOperation,
        k: i32,
        axes: crate::Axes,
    ) -> Result<TopKLayer<'network>> {
        check_network!(self, input);
        debug!(
            "add_topk input={} op={op:?} k={k} axes={axes:?}",
            tensor_dbg(self, input)
        );
        let axes_bits = axes.to_bits();
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_top_k(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
                op as i32,
                k,
                axes_bits,
            )
        } as *mut nvinfer1::ITopKLayer;
        TopKLayer::new(self.inner_as_ptr(), layer_ptr)
    }
    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addResize`].
    pub fn add_resize(&mut self, input: &'_ Tensor) -> Result<ResizeLayer<'network>> {
        check_network!(self, input);
        debug!("add_resize input={}", tensor_dbg(self, input));
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_resize(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
            )
        } as *mut nvinfer1::IResizeLayer;
        ResizeLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addGather`].
    pub fn add_gather(
        &'_ mut self,
        data: &'_ Tensor,
        indices: &'_ Tensor,
        axis: i32,
    ) -> Result<GatherLayer<'network>> {
        check_network!(self, data);
        check_network!(self, indices);
        debug!(
            "add_gather data={} indices={} axis={axis}",
            tensor_dbg(self, data),
            tensor_dbg(self, indices)
        );
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_gather(
                self.shim_net_ptr(),
                data.inner as *mut trtx_sys::shim::TrtxTensor,
                indices.inner as *mut trtx_sys::shim::TrtxTensor,
                axis,
            )
        } as *mut nvinfer1::IGatherLayer;
        GatherLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addScatter`].
    pub fn add_scatter(
        &mut self,
        data: &'_ Tensor,
        indices: &'_ Tensor,
        updates: &'_ Tensor,
        mode: trtx_sys::ScatterMode,
    ) -> Result<ScatterLayer<'network>> {
        check_network!(self, data);
        check_network!(self, indices);
        check_network!(self, updates);
        debug!(
            "add_scatter data={} indices={} updates={} mode={mode:?}",
            tensor_dbg(self, data),
            tensor_dbg(self, indices),
            tensor_dbg(self, updates)
        );
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_scatter(
                self.shim_net_ptr(),
                data.inner as *mut trtx_sys::shim::TrtxTensor,
                indices.inner as *mut trtx_sys::shim::TrtxTensor,
                updates.inner as *mut trtx_sys::shim::TrtxTensor,
                mode as i32,
            )
        } as *mut nvinfer1::IScatterLayer;
        ScatterLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addQuantize`].
    pub fn add_quantize(
        &'_ mut self,
        input: &'_ Tensor,
        scale: &'_ Tensor,
        output_type: trtx_sys::DataType,
    ) -> Result<QuantizeLayer<'network>> {
        check_network!(self, input);
        check_network!(self, scale);
        debug!(
            "add_quantize input={} scale={} output_type={output_type:?}",
            tensor_dbg(self, input),
            tensor_dbg(self, scale)
        );
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_quantize(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
                scale.inner as *mut trtx_sys::shim::TrtxTensor,
                output_type as i32,
            )
        } as *mut nvinfer1::IQuantizeLayer;
        QuantizeLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addDequantize`].
    pub fn add_dequantize(
        &mut self,
        input: &'_ Tensor,
        scale: &'_ Tensor,
        output_type: trtx_sys::DataType,
    ) -> Result<DequantizeLayer<'network>> {
        check_network!(self, input);
        check_network!(self, scale);
        debug!(
            "add_dequantize input={} scale={} output_type={output_type:?}",
            tensor_dbg(self, input),
            tensor_dbg(self, scale)
        );
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_dequantize(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
                scale.inner as *mut trtx_sys::shim::TrtxTensor,
                output_type as i32,
            )
        } as *mut nvinfer1::IDequantizeLayer;
        DequantizeLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addSelect`].
    pub fn add_select(
        &mut self,
        condition: &'_ Tensor,
        then_input: &'_ Tensor,
        else_input: &'_ Tensor,
    ) -> Result<SelectLayer<'network>> {
        check_network!(self, condition);
        check_network!(self, then_input);
        check_network!(self, else_input);
        debug!(
            "add_select condition={} then_input={} else_input={}",
            tensor_dbg(self, condition),
            tensor_dbg(self, then_input),
            tensor_dbg(self, else_input)
        );
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_select(
                self.shim_net_ptr(),
                condition.inner as *mut trtx_sys::shim::TrtxTensor,
                then_input.inner as *mut trtx_sys::shim::TrtxTensor,
                else_input.inner as *mut trtx_sys::shim::TrtxTensor,
            )
        } as *mut nvinfer1::ISelectLayer;
        SelectLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addPaddingNd`].
    pub fn add_padding(
        &mut self,
        input: &'_ Tensor,
        pre_padding: &[i64],
        post_padding: &[i64],
    ) -> Result<PaddingLayer<'network>> {
        check_network!(self, input);
        debug!(
            "add_padding input={} pre_padding={pre_padding:?} post_padding={post_padding:?}",
            tensor_dbg(self, input)
        );
        if pre_padding.len() != post_padding.len() {
            return Err(Error::Runtime(
                "pre_padding and post_padding must have the same length".to_string(),
            ));
        }
        let pre_td = slice_to_trtx_dims(pre_padding);
        let post_td = slice_to_trtx_dims(post_padding);
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_padding_nd(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
                &pre_td,
                &post_td,
            )
        } as *mut nvinfer1::IPaddingLayer;
        PaddingLayer::new(self.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addAssertion`].
    pub fn add_assertion(&mut self, condition: &'_ Tensor, message: &str) -> Result<()> {
        check_network!(self, condition);
        debug!(
            "add_assertion condition={} message={message:?}",
            tensor_dbg(self, condition)
        );
        let message_cstr = std::ffi::CString::new(message)?;
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_assertion(
                self.shim_net_ptr(),
                condition.inner as *mut trtx_sys::shim::TrtxTensor,
                message_cstr.as_ptr(),
            )
        } as *mut nvinfer1::IAssertionLayer;
        let _ = AssertionLayer::new(self.inner_as_ptr(), layer_ptr)?;
        Ok(())
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addLoop`].
    pub fn add_loop(&mut self) -> Result<Loop<'network>> {
        debug!("add_loop");
        let loop_ptr = unsafe { trtx_sys::shim::trtx_network_add_loop(self.shim_net_ptr()) }
            as *mut nvinfer1::ILoop;
        let loop_ptr = unsafe { loop_ptr.as_mut() }
            .ok_or_else(|| Error::Runtime("Failed to add loop".to_string()))?;
        Ok(Loop {
            inner: unsafe { Pin::new_unchecked(loop_ptr) },
            network: self.inner_as_ptr(),
        })
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addIfConditional`].
    pub fn add_if_conditional(&mut self) -> Result<IfConditional<'network>> {
        debug!("add_if_conditional");
        let if_ptr =
            unsafe { trtx_sys::shim::trtx_network_add_if_conditional(self.shim_net_ptr()) }
                as *mut nvinfer1::IIfConditional;
        let if_ptr = unsafe { if_ptr.as_mut() }
            .ok_or_else(|| Error::Runtime("Failed to add if conditional".to_string()))?;
        Ok(IfConditional {
            inner: unsafe { Pin::new_unchecked(if_ptr) },
            network: self.inner_as_ptr(),
        })
    }

    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addAttention`].
    /// Creates an attention block (internally creates [`AttentionInputLayer`] and [`AttentionOutputLayer`]).
    pub fn add_attention(
        &mut self,
        query: &'_ Tensor,
        key: &'_ Tensor,
        value: &'_ Tensor,
        norm_op: trtx_sys::AttentionNormalizationOp,
        causal: bool,
    ) -> Result<Attention<'network>> {
        check_network!(self, query);
        check_network!(self, key);
        check_network!(self, value);
        debug!(
            "add_attention query={} key={} value={} norm_op={norm_op:?} causal={causal}",
            tensor_dbg(self, query),
            tensor_dbg(self, key),
            tensor_dbg(self, value)
        );
        let attn_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_attention(
                self.shim_net_ptr(),
                query.inner as *mut trtx_sys::shim::TrtxTensor,
                key.inner as *mut trtx_sys::shim::TrtxTensor,
                value.inner as *mut trtx_sys::shim::TrtxTensor,
                norm_op as i32,
                causal as i32,
            )
        } as *mut nvinfer1::IAttention;
        let attn = unsafe { attn_ptr.as_mut() }
            .ok_or_else(|| Error::Runtime("Failed to add attention".to_string()))?;
        Ok(Attention {
            inner: unsafe { Pin::new_unchecked(attn) },
            network: self.inner_as_ptr(),
        })
    }

    #[cfg(feature = "v_1_4")]
    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addMoE`].
    pub fn add_moe(
        &mut self,
        hidden_states: &Tensor,
        selected_experts_for_tokens: &Tensor,
        scores_for_selected_experts: &Tensor,
    ) -> Result<MoELayer<'network>> {
        check_network!(self, hidden_states);
        check_network!(self, selected_experts_for_tokens);
        check_network!(self, scores_for_selected_experts);
        debug!(
            "add_moe hidden_states={} selected_experts_for_tokens={} scores_for_selected_experts={}",
            tensor_dbg(self, hidden_states),
            tensor_dbg(self, selected_experts_for_tokens),
            tensor_dbg(self, scores_for_selected_experts)
        );
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_moe(
                self.shim_net_ptr(),
                hidden_states.inner as *mut trtx_sys::shim::TrtxTensor,
                selected_experts_for_tokens.inner as *mut trtx_sys::shim::TrtxTensor,
                scores_for_selected_experts.inner as *mut trtx_sys::shim::TrtxTensor,
            )
        } as *mut nvinfer1::IMoELayer;
        MoELayer::new(self.inner_as_ptr(), layer_ptr)
    }

    #[cfg(feature = "v_1_4")]
    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addDistCollective`].
    ///
    /// Pass an empty `groups` slice so all ranks participate (`groups == nullptr`, `groupSize == 0` in C++).
    pub fn add_dist_collective(
        &mut self,
        input: &Tensor,
        dist_collective_op: CollectiveOperation,
        reduce_op: ReduceOperation,
        root: i64,
        groups: &[i64],
    ) -> Result<DistCollectiveLayer<'network>> {
        check_network!(self, input);
        debug!(
            "add_dist_collective input={} dist_collective_op={dist_collective_op:?} reduce_op={reduce_op:?} root={root} groups={groups:?}",
            tensor_dbg(self, input)
        );
        let (groups_ptr, group_size) = if groups.is_empty() {
            (std::ptr::null(), 0i64)
        } else {
            (groups.as_ptr(), groups.len() as i64)
        };
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_network_add_dist_collective(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
                dist_collective_op as i32,
                reduce_op as i32,
                root,
                groups_ptr,
                group_size,
            )
        } as *mut nvinfer1::IDistCollectiveLayer;
        DistCollectiveLayer::new(self.inner_as_ptr(), layer_ptr)
    }
}

// --- Network input/output iterators ---

/// Iterator over a [`NetworkDefinition`]'s input tensors. Created by [`NetworkDefinition::inputs`].
pub struct NetworkInputIter<'a, 'network> {
    network: &'a NetworkDefinition<'network>,
    index: i32,
    count: i32,
}

impl<'network> Iterator for NetworkInputIter<'_, 'network> {
    type Item = Tensor<'network>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.count {
            return None;
        }
        let tensor = self.network.input(self.index).expect("valid input index");
        self.index += 1;
        Some(tensor)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = (self.count - self.index).max(0) as usize;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for NetworkInputIter<'_, '_> {}

/// Iterator over a [`NetworkDefinition`]'s output tensors. Created by [`NetworkDefinition::outputs`].
pub struct NetworkOutputIter<'a, 'network> {
    network: &'a NetworkDefinition<'network>,
    index: i32,
    count: i32,
}

impl<'network> Iterator for NetworkOutputIter<'_, 'network> {
    type Item = Tensor<'network>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.count {
            return None;
        }
        let tensor = self.network.output(self.index).expect("valid output index");
        self.index += 1;
        Some(tensor)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = (self.count - self.index).max(0) as usize;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for NetworkOutputIter<'_, '_> {}

/// Iterator over a [`NetworkDefinition`]'s layers. Created by [`NetworkDefinition::layers`].
pub struct NetworkLayerIter<'a, 'network> {
    network: &'a NetworkDefinition<'network>,
    index: i32,
    count: i32,
}

impl<'network> Iterator for NetworkLayerIter<'_, 'network> {
    type Item = DynLayer<'network>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.count {
            return None;
        }
        let layer = self.network.layer(self.index).expect("valid layer index");
        self.index += 1;
        Some(layer)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = (self.count - self.index).max(0) as usize;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for NetworkLayerIter<'_, '_> {}

// --- IAttention ---

impl<'network> Attention<'network> {
    fn shim_ptr(&mut self) -> *mut trtx_sys::shim::TrtxAttention {
        unsafe {
            self.inner.as_mut().get_unchecked_mut() as *mut nvinfer1::IAttention
                as *mut trtx_sys::shim::TrtxAttention
        }
    }
    fn shim_ptr_const(&self) -> *const trtx_sys::shim::TrtxAttention {
        (&*self.inner) as *const nvinfer1::IAttention as *const trtx_sys::shim::TrtxAttention
    }
    fn tensor_shim(t: &Tensor) -> *mut trtx_sys::shim::TrtxTensor {
        t.inner as *mut trtx_sys::shim::TrtxTensor
    }

    /// See [`trtx_sys::nvinfer1::IAttention::setNormalizationOperation`].
    pub fn set_normalization_operation(
        &mut self,
        network: &mut NetworkDefinition,
        op: trtx_sys::AttentionNormalizationOp,
    ) -> Result<()> {
        check_network!(network, self);
        (unsafe {
            trtx_sys::shim::trtx_attention_set_normalization_operation(self.shim_ptr(), op as i32)
        } != 0)
            .ok_or_err(PropertySetAttempt::AttentionLayerNormalizationOp)
    }

    /// See [`trtx_sys::nvinfer1::IAttention::getNormalizationOperation`].
    pub fn normalization_operation(
        &self,
        network: &NetworkDefinition,
    ) -> trtx_sys::AttentionNormalizationOp {
        check_network!(network, self);
        let raw = unsafe {
            trtx_sys::shim::trtx_attention_get_normalization_operation(self.shim_ptr_const())
        };
        unsafe { std::mem::transmute::<i32, trtx_sys::AttentionNormalizationOp>(raw) }
    }

    /// See [`trtx_sys::nvinfer1::IAttention::setMask`].
    pub fn set_mask(&mut self, network: &mut NetworkDefinition, mask: &Tensor) -> Result<()> {
        check_network!(network, self);
        check_network!(network, mask);
        (unsafe {
            trtx_sys::shim::trtx_attention_set_mask(self.shim_ptr(), Self::tensor_shim(mask))
        } != 0)
            .ok_or_err(PropertySetAttempt::AttentionLayerMask)
    }

    /// See [`trtx_sys::nvinfer1::IAttention::getMask`]. Returns [`None`] if no mask is set.
    ///
    /// Note: C++ exposes `getMask` as a non-`const` method; this wrapper takes `&mut self` accordingly.
    pub fn mask(&mut self, network: &mut NetworkDefinition) -> Option<Tensor<'network>> {
        check_network!(network, self);
        let p =
            unsafe { trtx_sys::shim::trtx_attention_get_mask(self.shim_ptr()) } as *mut nvinfer1::ITensor;
        if p.is_null() {
            None
        } else {
            unsafe { Tensor::new(self.network, p).ok() }
        }
    }

    /// See [`trtx_sys::nvinfer1::IAttention::setCausal`].
    pub fn set_causal(&mut self, network: &mut NetworkDefinition, is_causal: bool) -> Result<()> {
        check_network!(network, self);
        (unsafe { trtx_sys::shim::trtx_attention_set_causal(self.shim_ptr(), is_causal as i32) }
            != 0)
            .ok_or_err(PropertySetAttempt::AttentionLayerCausal)
    }

    /// See [`trtx_sys::nvinfer1::IAttention::getCausal`].
    pub fn causal(&self, network: &NetworkDefinition) -> bool {
        check_network!(network, self);
        unsafe { trtx_sys::shim::trtx_attention_get_causal(self.shim_ptr_const()) != 0 }
    }

    /// See [`trtx_sys::nvinfer1::IAttention::setDecomposable`].
    pub fn set_decomposable(
        &mut self,
        network: &mut NetworkDefinition,
        decomposable: bool,
    ) -> Result<()> {
        check_network!(network, self);
        (unsafe {
            trtx_sys::shim::trtx_attention_set_decomposable(self.shim_ptr(), decomposable as i32)
        } != 0)
            .ok_or_err(PropertySetAttempt::AttentionLayerDecomposable)
    }

    /// See [`trtx_sys::nvinfer1::IAttention::getDecomposable`].
    pub fn decomposable(&self, network: &NetworkDefinition) -> bool {
        check_network!(network, self);
        unsafe { trtx_sys::shim::trtx_attention_get_decomposable(self.shim_ptr_const()) != 0 }
    }

    /// See [`trtx_sys::nvinfer1::IAttention::setInput`].
    pub fn set_input(
        &mut self,
        network: &mut NetworkDefinition,
        index: i32,
        input: &Tensor,
    ) -> Result<()> {
        check_network!(network, self);
        check_network!(network, input);
        (unsafe {
            trtx_sys::shim::trtx_attention_set_input(
                self.shim_ptr(),
                index,
                Self::tensor_shim(input),
            )
        } != 0)
            .ok_or_err(PropertySetAttempt::AttentionLayerInput)
    }

    /// See [`trtx_sys::nvinfer1::IAttention::getNbInputs`].
    pub fn num_inputs(&self, network: &NetworkDefinition) -> i32 {
        check_network!(network, self);
        unsafe { trtx_sys::shim::trtx_attention_get_nb_inputs(self.shim_ptr_const()) }
    }

    /// See [`trtx_sys::nvinfer1::IAttention::getInput`].
    pub fn input(&self, network: &NetworkDefinition, index: i32) -> Result<Tensor<'network>> {
        check_network!(network, self);
        let tensor_ptr =
            unsafe { trtx_sys::shim::trtx_attention_get_input(self.shim_ptr_const(), index) }
                as *mut nvinfer1::ITensor;
        unsafe { Tensor::new(self.network, tensor_ptr) }
    }

    #[deprecated = "use input instead"]
    pub fn get_input(&self, network: &NetworkDefinition, index: i32) -> Result<Tensor<'network>> {
        self.input(network, index)
    }

    /// See [`trtx_sys::nvinfer1::IAttention::getNbOutputs`].
    pub fn num_outputs(&self, network: &NetworkDefinition) -> i32 {
        check_network!(network, self);
        unsafe { trtx_sys::shim::trtx_attention_get_nb_outputs(self.shim_ptr_const()) }
    }

    /// See [`trtx_sys::nvinfer1::IAttention::getOutput`]. IAttention has one output (index 0).
    pub fn output(&self, network: &NetworkDefinition, index: i32) -> Result<Tensor<'network>> {
        check_network!(network, self);
        let tensor_ptr =
            unsafe { trtx_sys::shim::trtx_attention_get_output(self.shim_ptr_const(), index) }
                as *mut nvinfer1::ITensor;
        unsafe { Tensor::new(self.network, tensor_ptr) }
    }

    #[deprecated = "use output instead"]
    pub fn get_output(&self, network: &NetworkDefinition, index: i32) -> Result<Tensor<'network>> {
        self.output(network, index)
    }

    /// See [`trtx_sys::nvinfer1::IAttention::setName`].
    ///
    /// The C++ API requires a null-terminated name of at most 4096 bytes including the terminator.
    pub fn set_name(&mut self, network: &mut NetworkDefinition, name: &str) -> Result<()> {
        check_network!(network, self);
        let name = CString::new(name)?;
        (unsafe { trtx_sys::shim::trtx_attention_set_name(self.shim_ptr(), name.as_ptr()) } != 0)
            .ok_or_err(PropertySetAttempt::AttentionLayerName)
    }

    /// See [`trtx_sys::nvinfer1::IAttention::getName`].
    pub fn name(&self, network: &NetworkDefinition) -> String {
        check_network!(network, self);
        let name = unsafe { trtx_sys::shim::trtx_attention_get_name(self.shim_ptr_const()) };
        if name.is_null() {
            "(unamed)".to_string()
        } else {
            unsafe { CStr::from_ptr(name).to_string_lossy().to_string() }
        }
    }

    /// See [`trtx_sys::nvinfer1::IAttention::setNormalizationQuantizeScale`].
    pub fn set_normalization_quantize_scale(
        &mut self,
        network: &mut NetworkDefinition,
        tensor: &Tensor,
    ) -> Result<()> {
        check_network!(network, self);
        check_network!(network, tensor);
        (unsafe {
            trtx_sys::shim::trtx_attention_set_normalization_quantize_scale(
                self.shim_ptr(),
                Self::tensor_shim(tensor),
            )
        } != 0)
            .ok_or_err(PropertySetAttempt::AttentionLayerQuantizeScale)
    }

    /// See [`trtx_sys::nvinfer1::IAttention::getNormalizationQuantizeScale`].
    pub fn normalization_quantize_scale(
        &self,
        network: &NetworkDefinition,
    ) -> Option<Tensor<'network>> {
        check_network!(network, self);
        let p = unsafe {
            trtx_sys::shim::trtx_attention_get_normalization_quantize_scale(self.shim_ptr_const())
        } as *mut nvinfer1::ITensor;
        if p.is_null() {
            None
        } else {
            unsafe { Tensor::new(self.network, p).ok() }
        }
    }

    /// See [`trtx_sys::nvinfer1::IAttention::setNormalizationQuantizeToType`].
    pub fn set_normalization_quantize_to_type(
        &mut self,
        network: &mut NetworkDefinition,
        type_: DataType,
    ) -> Result<()> {
        check_network!(network, self);
        (unsafe {
            trtx_sys::shim::trtx_attention_set_normalization_quantize_to_type(
                self.shim_ptr(),
                type_ as i32,
            )
        } != 0)
            .ok_or_err(PropertySetAttempt::AttentionLayerQuantizeToType)
    }

    /// See [`trtx_sys::nvinfer1::IAttention::getNormalizationQuantizeToType`].
    pub fn normalization_quantize_to_type(&self, network: &NetworkDefinition) -> DataType {
        check_network!(network, self);
        let raw = unsafe {
            trtx_sys::shim::trtx_attention_get_normalization_quantize_to_type(self.shim_ptr_const())
        };
        unsafe { std::mem::transmute::<i32, DataType>(raw) }
    }

    #[deprecated = "use normalization_quantize_to_type instead"]
    pub fn get_normalization_quantize_to_type(&self, network: &NetworkDefinition) -> DataType {
        self.normalization_quantize_to_type(network)
    }

    /// See [`trtx_sys::nvinfer1::IAttention::setMetadata`].
    pub fn set_metadata(&mut self, network: &mut NetworkDefinition, metadata: &str) -> Result<()> {
        check_network!(network, self);
        let metadata_cstr = CString::new(metadata)?;
        (unsafe {
            trtx_sys::shim::trtx_attention_set_metadata(self.shim_ptr(), metadata_cstr.as_ptr())
        } != 0)
            .ok_or_err(PropertySetAttempt::AttentionLayerMetadata)
    }

    /// See [`trtx_sys::nvinfer1::IAttention::getMetadata`].
    pub fn metadata(&self, network: &NetworkDefinition) -> String {
        check_network!(network, self);
        let p = unsafe { trtx_sys::shim::trtx_attention_get_metadata(self.shim_ptr_const()) };
        if p.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(p).to_string_lossy().to_string() }
        }
    }

    #[cfg(feature = "v_1_4")]
    /// See [`trtx_sys::nvinfer1::IAttention::setNbRanks`].
    pub fn set_nb_ranks(&mut self, network: &mut NetworkDefinition, nb_ranks: i32) -> Result<()> {
        check_network!(network, self);
        (unsafe { trtx_sys::shim::trtx_attention_set_nb_ranks(self.shim_ptr(), nb_ranks) } != 0)
            .ok_or_err(PropertySetAttempt::AttentionLayerNumRanks)
    }

    #[cfg(feature = "v_1_4")]
    /// See [`trtx_sys::nvinfer1::IAttention::getNbRanks`].
    pub fn nb_ranks(&self, network: &NetworkDefinition) -> i32 {
        check_network!(network, self);
        unsafe { trtx_sys::shim::trtx_attention_get_nb_ranks(self.shim_ptr_const()) }
    }

    #[deprecated = "use nb_ranks instead"]
    pub fn get_nb_ranks(&self, network: &NetworkDefinition) -> i32 {
        self.nb_ranks(network)
    }
}

// --- Loop boundary layers (ILoop::addRecurrence, addTripLimit, addIterator, addLoopOutput) ---

impl<'network> Loop<'network> {
    fn shim_ptr(&mut self) -> *mut trtx_sys::shim::TrtxLoop {
        unsafe {
            self.inner.as_mut().get_unchecked_mut() as *mut nvinfer1::ILoop
                as *mut trtx_sys::shim::TrtxLoop
        }
    }
    fn tensor_shim(t: &Tensor) -> *mut trtx_sys::shim::TrtxTensor {
        t.inner as *mut trtx_sys::shim::TrtxTensor
    }

    /// See [`trtx_sys::nvinfer1::ILoop::addRecurrence`].
    pub fn add_recurrence(
        &mut self,
        network: &mut NetworkDefinition,
        initial_value: &'_ Tensor,
    ) -> Result<RecurrenceLayer<'network>> {
        check_network!(network, self);
        check_network!(network, initial_value);
        debug!(
            "Loop::add_recurrence initial_value={}",
            tensor_dbg(network, initial_value)
        );
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_loop_add_recurrence(
                self.shim_ptr(),
                Self::tensor_shim(initial_value),
            )
        } as *mut nvinfer1::IRecurrenceLayer;
        RecurrenceLayer::new(network.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::ILoop::addTripLimit`].
    pub fn add_trip_limit(
        &mut self,
        network: &mut NetworkDefinition,
        tensor: &'_ Tensor,
        limit: trtx_sys::TripLimit,
    ) -> Result<TripLimitLayer<'network>> {
        check_network!(network, self);
        check_network!(network, tensor);
        debug!(
            "Loop::add_trip_limit tensor={} limit={limit:?}",
            tensor_dbg(network, tensor)
        );
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_loop_add_trip_limit(
                self.shim_ptr(),
                Self::tensor_shim(tensor),
                limit as i32,
            )
        } as *mut nvinfer1::ITripLimitLayer;
        TripLimitLayer::new(network.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::ILoop::addIterator`].
    pub fn add_iterator(
        &mut self,
        network: &mut NetworkDefinition,
        tensor: &'_ Tensor,
        axis: i32,
        reverse: bool,
    ) -> Result<IteratorLayer<'network>> {
        check_network!(network, self);
        check_network!(network, tensor);
        debug!(
            "Loop::add_iterator tensor={} axis={axis} reverse={reverse}",
            tensor_dbg(network, tensor)
        );
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_loop_add_iterator(
                self.shim_ptr(),
                Self::tensor_shim(tensor),
                axis,
                reverse as i32,
            )
        } as *mut nvinfer1::IIteratorLayer;
        IteratorLayer::new(network.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::ILoop::addLoopOutput`].
    pub fn add_loop_output(
        &mut self,
        network: &mut NetworkDefinition,
        tensor: &'_ Tensor,
        output_kind: trtx_sys::LoopOutput,
        axis: i32,
    ) -> Result<LoopOutputLayer<'network>> {
        check_network!(network, self);
        check_network!(network, tensor);
        debug!(
            "Loop::add_loop_output tensor={} output_kind={output_kind:?} axis={axis}",
            tensor_dbg(network, tensor)
        );
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_loop_add_loop_output(
                self.shim_ptr(),
                Self::tensor_shim(tensor),
                output_kind as i32,
                axis,
            )
        } as *mut nvinfer1::ILoopOutputLayer;
        LoopOutputLayer::new(network.inner_as_ptr(), layer_ptr)
    }
}

// --- IfConditional boundary layers (IIfConditional::setCondition, addInput, addOutput) ---

impl<'network> IfConditional<'network> {
    fn shim_ptr(&mut self) -> *mut trtx_sys::shim::TrtxIfConditional {
        unsafe {
            self.inner.as_mut().get_unchecked_mut() as *mut nvinfer1::IIfConditional
                as *mut trtx_sys::shim::TrtxIfConditional
        }
    }
    fn tensor_shim(t: &Tensor) -> *mut trtx_sys::shim::TrtxTensor {
        t.inner as *mut trtx_sys::shim::TrtxTensor
    }

    /// See [`trtx_sys::nvinfer1::IIfConditional::setCondition`].
    pub fn set_condition(
        &mut self,
        network: &mut NetworkDefinition,
        condition: &'_ Tensor,
    ) -> Result<ConditionLayer<'network>> {
        check_network!(network, self);
        check_network!(network, condition);
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_if_conditional_set_condition(
                self.shim_ptr(),
                Self::tensor_shim(condition),
            )
        } as *mut nvinfer1::IConditionLayer;
        ConditionLayer::new(network.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::IIfConditional::addInput`].
    pub fn add_input(
        &mut self,
        network: &mut NetworkDefinition,
        input: &'_ Tensor,
    ) -> Result<IfConditionalInputLayer<'network>> {
        check_network!(network, self);
        check_network!(network, input);
        debug!(
            "IfConditional::add_input input={}",
            tensor_dbg(network, input)
        );
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_if_conditional_add_input(
                self.shim_ptr(),
                Self::tensor_shim(input),
            )
        } as *mut nvinfer1::IIfConditionalInputLayer;
        IfConditionalInputLayer::new(network.inner_as_ptr(), layer_ptr)
    }

    /// See [`trtx_sys::nvinfer1::IIfConditional::addOutput`].
    pub fn add_output(
        &mut self,
        network: &mut NetworkDefinition,
        true_output: &'_ Tensor,
        false_output: &'_ Tensor,
    ) -> Result<IfConditionalOutputLayer<'network>> {
        check_network!(network, self);
        check_network!(network, true_output);
        check_network!(network, false_output);
        debug!(
            "IfConditional::add_output true_output={} false_output={}",
            tensor_dbg(network, true_output),
            tensor_dbg(network, false_output)
        );
        let layer_ptr = unsafe {
            trtx_sys::shim::trtx_if_conditional_add_output(
                self.shim_ptr(),
                Self::tensor_shim(true_output),
                Self::tensor_shim(false_output),
            )
        } as *mut nvinfer1::IIfConditionalOutputLayer;
        IfConditionalOutputLayer::new(network.inner_as_ptr(), layer_ptr)
    }
}

// --- RecurrenceLayer: set_input(1, tensor) for value from inside loop ---

/// See [`trtx_sys::nvinfer1::IRecurrenceLayer`]. Input 0 = initial value (set at creation); input 1 = value from previous iteration (from inside loop).
impl<'network> RecurrenceLayer<'network> {}

// --- IteratorLayer: set_axis, set_reverse ---

impl IteratorLayer<'_> {
    /// See [`trtx_sys::nvinfer1::IIteratorLayer::setAxis`].
    pub fn set_axis(&mut self, network: &mut NetworkDefinition, axis: i32) {
        check_network!(network, self);
        unsafe { trtx_sys::shim::trtx_iterator_layer_set_axis(self.shim_layer_ptr(), axis) };
    }
    /// See [`trtx_sys::nvinfer1::IIteratorLayer::setReverse`].
    pub fn set_reverse(&mut self, network: &mut NetworkDefinition, reverse: bool) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_iterator_layer_set_reverse(self.shim_layer_ptr(), reverse as i32)
        };
    }
}

// --- LoopOutputLayer: get_loop_output, set_axis (for concatenation), set_input for index 1 ---

impl LoopOutputLayer<'_> {
    /// See [`trtx_sys::nvinfer1::ILoopOutputLayer::getLoopOutput`].
    pub fn loop_output(&self, network: &NetworkDefinition) -> trtx_sys::nvinfer1::LoopOutput {
        check_network!(network, self);
        let raw = unsafe {
            trtx_sys::shim::trtx_loop_output_layer_get_loop_output(self.shim_layer_ptr_const())
        };
        unsafe { std::mem::transmute::<i32, trtx_sys::nvinfer1::LoopOutput>(raw) }
    }

    #[deprecated = "use loop_output instead"]
    pub fn get_loop_output(&self, network: &NetworkDefinition) -> trtx_sys::nvinfer1::LoopOutput {
        self.loop_output(network)
    }
    /// See [`trtx_sys::nvinfer1::ILoopOutputLayer::setAxis`]. Ignored if output kind is kLAST_VALUE.
    pub fn set_axis(&mut self, network: &mut NetworkDefinition, axis: i32) {
        check_network!(network, self);
        unsafe { trtx_sys::shim::trtx_loop_output_layer_set_axis(self.shim_layer_ptr(), axis) };
    }
}

// --- TripLimitLayer: get_trip_limit (getter only) ---

impl TripLimitLayer<'_> {
    /// See [`trtx_sys::nvinfer1::ITripLimitLayer::getTripLimit`].
    pub fn trip_limit(&self, network: &NetworkDefinition) -> trtx_sys::nvinfer1::TripLimit {
        check_network!(network, self);
        let raw = unsafe {
            trtx_sys::shim::trtx_trip_limit_layer_get_trip_limit(self.shim_layer_ptr_const())
        };
        unsafe { std::mem::transmute::<i32, trtx_sys::nvinfer1::TripLimit>(raw) }
    }

    #[deprecated = "use trip_limit instead"]
    pub fn get_trip_limit(&self, network: &NetworkDefinition) -> trtx_sys::nvinfer1::TripLimit {
        self.trip_limit(network)
    }
}

impl<'builder> NetworkDefinition<'builder> {
    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addNormalization`].
    pub fn add_normalization(
        &mut self,
        input: &'_ Tensor,
        scale: &'_ Tensor,
        bias: &'_ Tensor,
        axes_mask: crate::Axes,
    ) -> Result<NormalizationLayer<'builder>> {
        check_network!(self, input);
        check_network!(self, scale);
        check_network!(self, bias);
        debug!(
            "add_normalization input={} scale={} bias={} axes_mask={axes_mask:?}",
            tensor_dbg(self, input),
            tensor_dbg(self, scale),
            tensor_dbg(self, bias)
        );
        let axes_bits = axes_mask.to_bits();
        let ptr = unsafe {
            trtx_sys::shim::trtx_network_add_normalization(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
                scale.inner as *mut trtx_sys::shim::TrtxTensor,
                bias.inner as *mut trtx_sys::shim::TrtxTensor,
                axes_bits,
            )
        } as *mut nvinfer1::INormalizationLayer;
        NormalizationLayer::new(self.inner_as_ptr(), ptr)
    }
    /// See [`trtx_sys::nvinfer1::INetworkDefinition::addNormalizationV2`].
    pub fn add_normalization_v2(
        &mut self,
        input: &'_ Tensor,
        scale: &'_ Tensor,
        bias: &'_ Tensor,
        axes_mask: crate::Axes,
    ) -> Result<NormalizationLayer<'builder>> {
        check_network!(self, input);
        check_network!(self, scale);
        check_network!(self, bias);
        debug!(
            "add_normalization_v2 input={} scale={} bias={} axes_mask={axes_mask:?}",
            tensor_dbg(self, input),
            tensor_dbg(self, scale),
            tensor_dbg(self, bias)
        );
        let axes_bits = axes_mask.to_bits();
        let ptr = unsafe {
            trtx_sys::shim::trtx_network_add_normalization_v2(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
                scale.inner as *mut trtx_sys::shim::TrtxTensor,
                bias.inner as *mut trtx_sys::shim::TrtxTensor,
                axes_bits,
            )
        } as *mut nvinfer1::INormalizationLayer;
        NormalizationLayer::new(self.inner_as_ptr(), ptr)
    }

    /// See [y nvinfer1::INetworkDefinition::setErrorRecorder]
    ///
    /// The Rust bindings only allow setting the error recorder once
    pub fn set_error_recorder(&mut self, error_recorder: Box<dyn RecordError>) -> Result<()> {
        let error_recorder = ErrorRecorder::new(error_recorder)?;
        if self.error_recorder.is_some() {
            // would need to make sure that we don't destroy a monitor still in use
            // could offer this as an unsafe method for users who only set this when there is no
            // build process active. Or we only accept a ref to progress monitor and force user
            // via lifetimes to keep this alive for builder config lifetime
            panic!("Setting a progress monitor more than once not supported at the moment");
        }
        self.error_recorder = Some(error_recorder);
        let rec = self
            .error_recorder
            .as_mut()
            .unwrap()
            .as_trt_error_recorder();
        #[cfg(not(feature = "mock"))]
        unsafe {
            trtx_sys::shim::trtx_network_set_error_recorder(
                self.shim_net_ptr(),
                rec as *mut std::ffi::c_void,
            )
        };
        Ok(())
    }

    pub fn add_grid_sample(
        &mut self,
        input: &'_ Tensor,
        grid: &'_ Tensor,
    ) -> Result<GridSampleLayer<'builder>> {
        check_network!(self, input);
        check_network!(self, grid);

        let ptr = unsafe {
            trtx_sys::shim::trtx_network_add_grid_sample(
                self.shim_net_ptr(),
                input.inner as *mut trtx_sys::shim::TrtxTensor,
                grid.inner as *mut trtx_sys::shim::TrtxTensor,
            )
        } as *mut nvinfer1::IGridSampleLayer;
        GridSampleLayer::new(self.inner_as_ptr(), ptr)
    }
}

impl<'network> GridSampleLayer<'network> {
    /// See [nvinfer1::IGridSampleLayer::setInterpolationMode]
    pub fn set_interpolation_mode(
        &mut self,
        network: &mut NetworkDefinition,
        mode: InterpolationMode,
    ) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_grid_sample_layer_set_interpolation_mode(
                self.shim_layer_ptr(),
                mode as i32,
            )
        };
    }
    /// See [nvinfer1::IGridSampleLayer::getInterpolationMode]
    pub fn interpolation_mode(&self, network: &NetworkDefinition) -> InterpolationMode {
        check_network!(network, self);
        let raw = unsafe {
            trtx_sys::shim::trtx_grid_sample_layer_get_interpolation_mode(
                self.shim_layer_ptr_const(),
            )
        };
        unsafe { std::mem::transmute::<i32, InterpolationMode>(raw) }
    }
    /// See [nvinfer1::IGridSampleLayer::setSampleMode]
    pub fn set_sample_mode(&mut self, network: &mut NetworkDefinition, mode: SampleMode) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_grid_sample_layer_set_sample_mode(
                self.shim_layer_ptr(),
                mode as i32,
            )
        };
    }
    /// See [nvinfer1::IGridSampleLayer::getSampleMode]
    pub fn sample_mode(&self, network: &NetworkDefinition) -> SampleMode {
        check_network!(network, self);
        let raw = unsafe {
            trtx_sys::shim::trtx_grid_sample_layer_get_sample_mode(self.shim_layer_ptr_const())
        };
        unsafe { std::mem::transmute::<i32, SampleMode>(raw) }
    }
    /// See [nvinfer1::IGridSampleLayer::setAlignCorners]
    pub fn set_align_corners(&mut self, network: &mut NetworkDefinition, align_corners: bool) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_grid_sample_layer_set_align_corners(
                self.shim_layer_ptr(),
                align_corners as i32,
            )
        };
    }
    /// See [nvinfer1::IGridSampleLayer::getAlignCorners]
    pub fn align_corners(&self, network: &NetworkDefinition) -> bool {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_grid_sample_layer_get_align_corners(self.shim_layer_ptr_const())
                != 0
        }
    }
}

impl<'network> CastLayer<'network> {
    /// See [nvinfer1::ICastLayer::setToType]
    pub fn set_to_type(&mut self, network: &mut NetworkDefinition<'_>, data_type: DataType) {
        check_network!(network, self);
        unsafe {
            trtx_sys::shim::trtx_cast_layer_set_to_type(
                self.shim_layer_ptr(),
                data_type as i32,
            )
        };
    }

    /// See [nvinfer1::ICastLayer::getToType]
    pub fn to_type(&self, network: &NetworkDefinition<'_>) -> DataType {
        check_network!(network, self);
        let raw = unsafe {
            trtx_sys::shim::trtx_cast_layer_get_to_type(self.shim_layer_ptr_const())
        };
        unsafe { std::mem::transmute::<i32, DataType>(raw) }
    }
}

#[cfg(test)]
mod test {
    use trtx_sys::LayerType;

    use crate::{Builder, Logger};

    #[test]
    #[cfg(not(feature = "mock"))]
    fn test_get_layer() {
        let logger = Logger::stderr().unwrap();
        let mut builder = Builder::new(&logger).unwrap();
        let mut network = builder.create_network(0).unwrap();
        let input = network
            .add_input("a", trtx_sys::DataType::kFLOAT, &[1])
            .unwrap();
        let a = network
            .add_activation(&input, trtx_sys::ActivationType::kRELU)
            .unwrap()
            .output(&network, 0)
            .unwrap();
        let b = network
            .add_activation(&a, trtx_sys::ActivationType::kRELU)
            .unwrap()
            .output(&network, 0)
            .unwrap();
        let c = network
            .add_activation(&b, trtx_sys::ActivationType::kRELU)
            .unwrap()
            .output(&network, 0)
            .unwrap();
        a.set_name(&mut network, "Fritz").unwrap();
        b.set_name(&mut network, "Adam").unwrap();
        c.set_name(&mut network, "James").unwrap();

        assert_eq!(
            &network
                .layer(0)
                .unwrap()
                .output(&network, 0)
                .unwrap()
                .name(&network)
                .unwrap(),
            "Fritz"
        );
        assert_eq!(
            &network
                .layer(1)
                .unwrap()
                .output(&network, 0)
                .unwrap()
                .name(&network)
                .unwrap(),
            "Adam"
        );
        assert_eq!(
            &network
                .layer(2)
                .unwrap()
                .output(&network, 0)
                .unwrap()
                .name(&network)
                .unwrap(),
            "James"
        );
        assert_eq!(
            network.layer(2).unwrap().layer_type_dynamic(),
            LayerType::kACTIVATION
        );
        network
            .layer(1)
            .unwrap()
            .set_name(&mut network, "Eva")
            .unwrap();
        assert_eq!(
            &network
                .layer(1)
                .unwrap()
                .output(&network, 0)
                .unwrap()
                .name(&network)
                .unwrap(),
            &network
                .layer(2)
                .unwrap()
                .input(&network, 0)
                .unwrap()
                .name(&network)
                .unwrap(),
        );
        assert_eq!(
            "Adam",
            &network
                .layer(2)
                .unwrap()
                .input(&network, 0)
                .unwrap()
                .name(&network)
                .unwrap()
        );
        assert_eq!(&network.layer(1).unwrap().name(&network), "Eva");
    }

    #[test]
    #[cfg(not(feature = "mock"))]
    fn test_inputs_outputs_iter() {
        let logger = Logger::stderr().unwrap();
        let mut builder = Builder::new(&logger).unwrap();
        let mut network = builder.create_network(0).unwrap();
        let a = network
            .add_input("input_a", trtx_sys::DataType::kFLOAT, &[1])
            .unwrap();
        let b = network
            .add_input("input_b", trtx_sys::DataType::kFLOAT, &[1])
            .unwrap();
        let out = network
            .add_elementwise(&a, &b, trtx_sys::ElementWiseOperation::kSUM)
            .unwrap()
            .output(&network, 0)
            .unwrap();
        out.set_name(&mut network, "output_c").unwrap();
        network.mark_output(&out);

        let input_names: Vec<_> = network
            .inputs()
            .map(|t| t.name(&network).unwrap())
            .collect();
        assert_eq!(input_names, ["input_a", "input_b"]);
        assert_eq!(network.inputs().len(), 2);

        let output_names: Vec<_> = network
            .outputs()
            .map(|t| t.name(&network).unwrap())
            .collect();
        assert_eq!(output_names, ["output_c"]);
        assert_eq!(network.outputs().len(), 1);

        // equivalent to the old loop pattern
        let mut old_style = Vec::new();
        for i in 0..network.nb_inputs() {
            old_style.push(network.input(i).unwrap().name(&network).unwrap());
        }
        assert_eq!(input_names, old_style);
    }

    #[test]
    #[cfg(not(feature = "mock"))]
    fn test_layers_iter() {
        use trtx_sys::LayerType;

        let logger = Logger::stderr().unwrap();
        let mut builder = Builder::new(&logger).unwrap();
        let mut network = builder.create_network(0).unwrap();
        let input = network
            .add_input("a", trtx_sys::DataType::kFLOAT, &[1])
            .unwrap();
        network
            .add_activation(&input, trtx_sys::ActivationType::kRELU)
            .unwrap();
        network
            .add_activation(&input, trtx_sys::ActivationType::kSIGMOID)
            .unwrap();

        assert_eq!(network.layers().len(), 2);
        let types: Vec<_> = network.layers().map(|l| l.layer_type_dynamic()).collect();
        assert_eq!(types, [LayerType::kACTIVATION, LayerType::kACTIVATION]);
    }
}
