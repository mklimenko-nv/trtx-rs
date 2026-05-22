//! Optimization profile for dynamic input shapes (min / opt / max dimensions).
//!
//! [`OptimizationProfile`] wraps [`trtx_sys::nvinfer1::IOptimizationProfile`] (C++ [`nvinfer1::IOptimizationProfile`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_optimization_profile.html)).

use std::{ffi::CString, marker::PhantomData};

use crate::{error::PropertySetAttempt, Error, Result};
use trtx_sys::nvinfer1;
use trtx_sys::shim::{
    trtx_optimization_profile_get_dimensions, trtx_optimization_profile_get_extra_memory_target,
    trtx_optimization_profile_is_valid, trtx_optimization_profile_set_dimensions,
    trtx_optimization_profile_set_extra_memory_target,
    trtx_optimization_profile_set_shape_values_v2, TrtxDims, TrtxOptimizationProfile,
};
use trtx_sys::{Dims64, OptProfileSelector};

/// [nvinfer1::IOptimizationProfile] — C++ [`nvinfer1::IOptimizationProfile`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_optimization_profile.html).
///
/// The profile is owned by the [`crate::Builder`] that created it; this
/// wrapper does not free the C++ object on drop.
pub struct OptimizationProfile<'builder> {
    pub(crate) inner: *mut TrtxOptimizationProfile,
    _builder: PhantomData<&'builder nvinfer1::IBuilder>,
}

fn dims_to_trtx(dims: &Dims64) -> TrtxDims {
    // Dims64 and TrtxDims have identical layout (static_assert in trtx_shim.cpp).
    TrtxDims {
        nb_dims: dims.nbDims,
        d: dims.d,
    }
}

fn trtx_to_dims(d: TrtxDims) -> Dims64 {
    Dims64 {
        nbDims: d.nb_dims,
        d: d.d,
    }
}

impl<'builder> OptimizationProfile<'builder> {
    pub fn from_raw(profile: &'builder mut nvinfer1::IOptimizationProfile) -> Self {
        Self {
            inner: profile as *mut nvinfer1::IOptimizationProfile as *mut TrtxOptimizationProfile,
            _builder: Default::default(),
        }
    }

    /// Pointer expected by autocxx-bound APIs that still take
    /// `&mut nvinfer1::IOptimizationProfile`. Removed once IBuilderConfig migrates.
    pub(crate) fn as_autocxx_mut(&mut self) -> &mut nvinfer1::IOptimizationProfile {
        unsafe { &mut *(self.inner as *mut nvinfer1::IOptimizationProfile) }
    }

    /// See [nvinfer1::IOptimizationProfile::getDimensions]
    pub fn dimensions(&self, input_name: &str, select: OptProfileSelector) -> Dims64 {
        let input_name_c =
            CString::new(input_name).expect("User provided string that contains \\0 characters");
        let raw = unsafe {
            trtx_optimization_profile_get_dimensions(
                self.inner,
                input_name_c.as_ptr(),
                select as i32,
            )
        };
        trtx_to_dims(raw)
    }

    /// See [nvinfer1::IOptimizationProfile::setDimensions]
    pub fn set_dimensions(
        &mut self,
        input_name: &str,
        select: OptProfileSelector,
        dims: &Dims64,
    ) -> Result<()> {
        let input_name_c =
            CString::new(input_name).expect("User provided string that contains \\0 characters");
        let td = dims_to_trtx(dims);
        let ok = unsafe {
            trtx_optimization_profile_set_dimensions(
                self.inner,
                input_name_c.as_ptr(),
                select as i32,
                &td,
            )
        };
        if ok != 0 {
            Ok(())
        } else {
            Err(Error::FailedToSetProperty(
                PropertySetAttempt::OptimizationProfileSetDimensions,
            ))
        }
    }

    /// See [nvinfer1::IOptimizationProfile::isValid]
    pub fn is_valid(&self) -> bool {
        unsafe { trtx_optimization_profile_is_valid(self.inner) != 0 }
    }

    /// See [nvinfer1::IOptimizationProfile::setExtraMemoryTarget]
    pub fn set_extra_memory_target(&mut self, target: f32) -> Result<()> {
        let ok = unsafe { trtx_optimization_profile_set_extra_memory_target(self.inner, target) };
        if ok != 0 {
            Ok(())
        } else {
            Err(Error::FailedToSetProperty(
                PropertySetAttempt::OptimizationProfileSetExtraMemoryTarget,
            ))
        }
    }

    /// See [nvinfer1::IOptimizationProfile::getExtraMemoryTarget]
    pub fn extra_memory_target(&self) -> f32 {
        unsafe { trtx_optimization_profile_get_extra_memory_target(self.inner) }
    }

    /// See [nvinfer1::IOptimizationProfile::setShapeValuesV2]
    pub fn set_shape_values_v2(
        &mut self,
        input_name: &str,
        select: OptProfileSelector,
        values: &[i64],
    ) -> Result<()> {
        let input_name_c =
            CString::new(input_name).expect("User provided string that contains \\0 characters");
        let ok = unsafe {
            trtx_optimization_profile_set_shape_values_v2(
                self.inner,
                input_name_c.as_ptr(),
                select as i32,
                values.as_ptr(),
                values.len().try_into().expect("Vector too long for i32"),
            )
        };
        if ok != 0 {
            Ok(())
        } else {
            Err(Error::FailedToSetProperty(
                PropertySetAttempt::OptimizationProfileSetShapeValues,
            ))
        }
    }
}
