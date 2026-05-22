//! Engine inspector (layer / engine introspection as text or JSON).
//!
//! [`EngineInspector`] wraps [`trtx_sys::nvinfer1::IEngineInspector`] (C++ [`nvinfer1::IEngineInspector`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_engine_inspector.html)).

use crate::{Error, Result};
use std::{ffi::CStr, marker::PhantomData};

use trtx_sys::nvinfer1;
use trtx_sys::shim::{
    trtx_engine_inspector_destroy, trtx_engine_inspector_get_engine_information,
    trtx_engine_inspector_get_layer_information, TrtxEngineInspector,
};
use trtx_sys::LayerInformationFormat;

/// [`trtx_sys::nvinfer1::IEngineInspector`] — C++ [`nvinfer1::IEngineInspector`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_engine_inspector.html).
pub struct EngineInspector<'engine> {
    pub(crate) inner: *mut TrtxEngineInspector,
    pub(crate) _engine: PhantomData<&'engine nvinfer1::ICudaEngine>,
}

impl<'engine> EngineInspector<'engine> {
    pub(crate) unsafe fn from_raw(ptr: *mut nvinfer1::IEngineInspector) -> Self {
        Self {
            inner: ptr as *mut TrtxEngineInspector,
            _engine: Default::default(),
        }
    }

    /// Returns layer information for the given layer index in the requested format.
    /// See [`trtx_sys::nvinfer1::IEngineInspector::getLayerInformation`].
    pub fn layer_information(
        &mut self,
        layer_index: i32,
        format: LayerInformationFormat,
    ) -> Result<String> {
        let ptr = unsafe {
            trtx_engine_inspector_get_layer_information(self.inner, layer_index, format as i32)
        };
        if ptr.is_null() {
            return Err(Error::Runtime(
                "Could not get layer information".to_string(),
            ));
        }
        Ok(unsafe { CStr::from_ptr(ptr) }.to_str()?.to_string())
    }

    #[deprecated = "use layer_information instead"]
    pub fn get_layer_information(
        &mut self,
        layer_index: i32,
        format: LayerInformationFormat,
    ) -> Result<String> {
        self.layer_information(layer_index, format)
    }

    /// Returns engine information in the requested format.
    /// See [`trtx_sys::nvinfer1::IEngineInspector::getEngineInformation`].
    pub fn engine_information(&self, format: LayerInformationFormat) -> Result<String> {
        let ptr =
            unsafe { trtx_engine_inspector_get_engine_information(self.inner, format as i32) };
        if ptr.is_null() {
            return Err(Error::Runtime(
                "Could not get layer information".to_string(),
            ));
        }
        Ok(unsafe { CStr::from_ptr(ptr) }.to_str()?.to_string())
    }

    #[deprecated = "use engine_information instead"]
    pub fn get_engine_information(&self, format: LayerInformationFormat) -> Result<String> {
        self.engine_information(format)
    }
}

impl Drop for EngineInspector<'_> {
    fn drop(&mut self) {
        if !self.inner.is_null() {
            unsafe { trtx_engine_inspector_destroy(self.inner) };
        }
    }
}
