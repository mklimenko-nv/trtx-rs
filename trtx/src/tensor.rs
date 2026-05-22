use std::pin::Pin;

use crate::{network::check_network, Error, NetworkDefinition, Result};
use trtx_sys::shim::{
    trtx_tensor_get_dimensions, trtx_tensor_get_name, trtx_tensor_get_type,
    trtx_tensor_is_execution_tensor, trtx_tensor_is_network_input,
    trtx_tensor_is_network_output, trtx_tensor_is_shape_tensor, trtx_tensor_set_allowed_formats,
    trtx_tensor_set_dimension_name, trtx_tensor_set_dimensions, trtx_tensor_set_name, TrtxDims,
    TrtxTensor,
};
use trtx_sys::{nvinfer1, DataType, Dims64};

/// [`trtx_sys::nvinfer1::ITensor`] — C++ [`nvinfer1::ITensor`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_tensor.html).
///
/// The inner pointer is the autocxx-typed `*mut nvinfer1::ITensor` for now so
/// callers inside [`crate::network`] can continue passing tensors into the
/// still-autocxx-bound layer methods (`pin_mut()` / `as_ref()`). The public
/// API in this file talks to the C shim by casting to [`TrtxTensor`].
#[derive(Clone, Copy)]
pub struct Tensor<'network> {
    pub(crate) inner: *mut nvinfer1::ITensor,
    pub(crate) network: &'network nvinfer1::INetworkDefinition,
}
impl Tensor<'_> {
    pub(crate) unsafe fn new(
        network: *const nvinfer1::INetworkDefinition,
        ptr: *mut nvinfer1::ITensor,
    ) -> Result<Self> {
        unsafe {
            if ptr.is_null() {
                return Err(Error::GetTensorFailed);
            }
            Ok(Self {
                inner: ptr,
                network: network.as_ref().unwrap(),
            })
        }
    }

    #[allow(clippy::mut_from_ref)]
    pub(crate) fn pin_mut(&self) -> Pin<&mut nvinfer1::ITensor> {
        unsafe { Pin::new_unchecked(self.inner.as_mut().unwrap()) }
    }
    pub(crate) fn as_ref(&self) -> &nvinfer1::ITensor {
        unsafe { self.inner.as_ref().unwrap() }
    }
    #[allow(clippy::mut_from_ref)]
    pub(crate) fn as_mut(&self) -> &mut nvinfer1::ITensor {
        unsafe { self.inner.as_mut().unwrap() }
    }

    fn shim(&self) -> *mut TrtxTensor {
        self.inner as *mut TrtxTensor
    }

    /// See [nvinfer1::ITensor::getName]
    pub fn name(&self, network: &NetworkDefinition) -> Result<String> {
        check_network!(network, self);
        let name_ptr = unsafe { trtx_tensor_get_name(self.shim()) };
        if name_ptr.is_null() {
            return Err(Error::Runtime("Failed to get tensor name".to_string()));
        }
        unsafe { Ok(std::ffi::CStr::from_ptr(name_ptr).to_str()?.to_string()) }
    }

    /// See [nvinfer1::ITensor::setName]
    pub fn set_name(&self, network: &'_ mut NetworkDefinition, name: &str) -> Result<()> {
        check_network!(network, self);
        let name_cstr = std::ffi::CString::new(name)?;
        unsafe { trtx_tensor_set_name(self.shim(), name_cstr.as_ptr()) };
        Ok(())
    }

    /// See [nvinfer1::ITensor::setDimensionName]
    pub fn set_dimension_name(
        &self,
        network: &'_ mut NetworkDefinition,
        index: i32,
        name: &str,
    ) -> Result<()> {
        check_network!(network, self);
        let name_cstr = std::ffi::CString::new(name)?;
        unsafe { trtx_tensor_set_dimension_name(self.shim(), index, name_cstr.as_ptr()) };
        Ok(())
    }

    /// See [nvinfer1::ITensor::setDimensions]
    pub fn set_dimensions(&mut self, network: &mut NetworkDefinition, dims: &[i64]) {
        check_network!(network, self);
        let dims = Dims64::from_slice(dims);
        let td = TrtxDims {
            nb_dims: dims.nbDims,
            d: dims.d,
        };
        unsafe { trtx_tensor_set_dimensions(self.shim(), &td) };
    }

    /// See [nvinfer1::ITensor::getDimensions]
    pub fn dimensions(&self, network: &NetworkDefinition) -> Result<Vec<i64>> {
        check_network!(network, self);
        let result = unsafe { trtx_tensor_get_dimensions(self.shim()) };
        if result.nb_dims < 0 || result.nb_dims >= 8 {
            let tensor_name = self
                .name(network)
                .unwrap_or_else(|e| format!("<failed to get tensor name: {e}>"));
            return Err(Error::FailedToGetTensorDimensions { tensor_name });
        }
        Ok(result.d[..result.nb_dims as usize].to_vec())
    }

    /// See [nvinfer1::ITensor::isExecutionTensor]
    pub fn is_execution_tensor(&self, network: &NetworkDefinition) -> bool {
        check_network!(network, self);
        unsafe { trtx_tensor_is_execution_tensor(self.shim()) != 0 }
    }

    /// See [nvinfer1::ITensor::isShapeTensor]
    pub fn is_shape_tensor(&self, network: &NetworkDefinition) -> bool {
        check_network!(network, self);
        unsafe { trtx_tensor_is_shape_tensor(self.shim()) != 0 }
    }

    /// See [nvinfer1::ITensor::isNetworkInput]
    pub fn is_network_input(&self, network: &NetworkDefinition) -> bool {
        check_network!(network, self);
        unsafe { trtx_tensor_is_network_input(self.shim()) != 0 }
    }

    /// See [nvinfer1::ITensor::isNetworkOutput]
    pub fn is_network_output(&self, network: &NetworkDefinition) -> bool {
        check_network!(network, self);
        unsafe { trtx_tensor_is_network_output(self.shim()) != 0 }
    }

    /// See [nvinfer1::ITensor::getType]
    pub fn data_type(&self, network: &NetworkDefinition) -> DataType {
        check_network!(network, self);
        let raw = unsafe { trtx_tensor_get_type(self.shim()) };
        unsafe { std::mem::transmute::<i32, DataType>(raw) }
    }

    /// See [nvinfer1::ITensor::getType]
    pub fn r#type(&self, network: &NetworkDefinition) -> DataType {
        self.data_type(network)
    }

    /// See [nvinfer1::ITensor::getType]
    pub fn get_type(&self, network: &NetworkDefinition) -> DataType {
        self.r#type(network)
    }

    /// Set allowed tensor formats (bitmask of TensorFormat). E.g. 1u32 << TensorFormat::kHWC for channels-last.
    /// TensorRT may insert reformat layers when connecting tensors with different formats.
    ///
    /// See [nvinfer1::ITensor::setAllowedFormats]
    pub fn set_allowed_formats(
        &mut self,
        network: &mut NetworkDefinition,
        formats: u32,
    ) -> Result<()> {
        check_network!(network, self);
        unsafe { trtx_tensor_set_allowed_formats(self.shim(), formats) };
        Ok(())
    }
}
