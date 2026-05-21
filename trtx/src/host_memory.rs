//! Host memory buffer returned by the TensorRT builder (serialized engines, etc.).
//!
//! [`HostMemory`] wraps [`trtx_sys::nvinfer1::IHostMemory`] (C++ [`nvinfer1::IHostMemory`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_host_memory.html)).

use core::slice;
use std::marker::PhantomData;
use std::ops::Deref;
use trtx_sys::nvinfer1;
use trtx_sys::shim::{
    trtx_host_memory_data, trtx_host_memory_destroy, trtx_host_memory_size,
    trtx_host_memory_type, TrtxHostMemory,
};
use trtx_sys::DataType;

/// [`trtx_sys::nvinfer1::IHostMemory`] — C++ [`nvinfer1::IHostMemory`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_host_memory.html).
pub struct HostMemory<'builder> {
    inner: *mut TrtxHostMemory,
    _builder: PhantomData<&'builder nvinfer1::IBuilder>,
    #[cfg(feature = "mock")]
    mock_data: Vec<u8>,
}

impl<'builder> HostMemory<'builder> {
    /// Assumes ownership of the pointer; the C++ `IHostMemory` will be deleted
    /// when this `HostMemory` is dropped. The pointer flavor is whatever the
    /// caller has handy (raw `nvinfer1::IHostMemory*` from autocxx during the
    /// migration, or `TrtxHostMemory*` from the flat C shim) — both are
    /// bit-compatible representations of the same C++ object.
    pub(crate) unsafe fn from_raw(ptr: *mut nvinfer1::IHostMemory) -> Self {
        HostMemory {
            inner: ptr as *mut TrtxHostMemory,
            _builder: Default::default(),
            #[cfg(feature = "mock")]
            mock_data: Default::default(),
        }
    }

    pub fn data_type(&self) -> DataType {
        if cfg!(feature = "mock") {
            DataType::kINT8
        } else {
            let raw = unsafe { trtx_host_memory_type(self.inner) };
            unsafe { std::mem::transmute::<i32, DataType>(raw) }
        }
    }
}

impl Drop for HostMemory<'_> {
    fn drop(&mut self) {
        if !self.inner.is_null() {
            unsafe { trtx_host_memory_destroy(self.inner) };
        }
    }
}

#[cfg(feature = "mock")]
impl<'memory> AsRef<[u8]> for HostMemory<'memory> {
    fn as_ref(&self) -> &[u8] {
        &self.mock_data
    }
}
#[cfg(not(feature = "mock"))]
impl<'memory> AsRef<[u8]> for HostMemory<'memory> {
    fn as_ref(&self) -> &'memory [u8] {
        unsafe {
            let ptr = trtx_host_memory_data(self.inner) as *const u8;
            let len = trtx_host_memory_size(self.inner);
            slice::from_raw_parts(ptr, len)
        }
    }
}

impl<'builder> Deref for HostMemory<'builder> {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_ref()
    }
}
