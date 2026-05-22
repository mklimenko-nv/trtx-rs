//! Builder configuration for TensorRT engine builds.
//!
//! Wraps [`trtx_sys::nvinfer1::IBuilderConfig`]; C++: [`nvinfer1::IBuilderConfig`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_builder_config.html).

use std::marker::PhantomData;
use std::pin::Pin;

use crate::error::PropertySetAttempt;
use crate::interfaces::MonitorProgress;
use crate::interfaces::ProgressMonitor;
use crate::optimization_profile::OptimizationProfile;
use crate::Builder;
use crate::Error;
use crate::Result;
use trtx_sys::nvinfer1;
use trtx_sys::shim::{self as shim, TrtxBuilderConfig};
use trtx_sys::{
    BuilderFlag, DeviceType, EngineCapability, HardwareCompatibilityLevel, MemoryPoolType,
    PreviewFeature, ProfilingVerbosity, RuntimePlatform, TilingOptimizationLevel,
};

#[cfg(not(feature = "enterprise"))]
use trtx_sys::ComputeCapability;

/// [`trtx_sys::nvinfer1::IBuilderConfig`] — C++ [`nvinfer1::IBuilderConfig`](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/_static/cpp-api/classnvinfer1_1_1_i_builder_config.html).
pub struct BuilderConfig<'builder> {
    pub(crate) inner: *mut TrtxBuilderConfig,
    progress_monitor: Option<Pin<Box<ProgressMonitor>>>,
    _builder: PhantomData<&'builder Builder<'builder>>,
}

impl<'builder> BuilderConfig<'builder> {
    pub(crate) fn new(builder_config: *mut nvinfer1::IBuilderConfig) -> Result<Self> {
        #[cfg(not(feature = "mock"))]
        if builder_config.is_null() {
            return Err(Error::BuilderConfigCreationFailed);
        }
        Ok(Self {
            inner: builder_config as *mut TrtxBuilderConfig,
            progress_monitor: None,
            _builder: Default::default(),
        })
    }

    /// See [IBuilderConfig::setProgressMonitor]
    /// The Rust bindings only allow setting the progress monitor once per builder config object
    pub fn set_progress_monitor(
        &mut self,
        progress_monitor: Box<dyn MonitorProgress>,
    ) -> Result<()> {
        let progress_monitor = ProgressMonitor::new(progress_monitor)?;
        if self.progress_monitor.is_some() {
            panic!("Setting a progress monitor more than once not supported at the moment");
        }
        self.progress_monitor = Some(progress_monitor);
        #[cfg(not(feature = "mock"))]
        unsafe {
            shim::trtx_builder_config_set_progress_monitor(
                self.inner,
                self.progress_monitor
                    .as_mut()
                    .expect("progress_monitor can't be empty. we just set it")
                    .as_trt_progress_monitor() as *mut std::ffi::c_void,
            )
        };
        Ok(())
    }

    /// See [IBuilderConfig::setMemoryPoolLimit]
    pub fn set_memory_pool_limit(&mut self, pool: MemoryPoolType, size: usize) {
        #[cfg(not(feature = "mock"))]
        unsafe {
            shim::trtx_builder_config_set_memory_pool_limit(self.inner, pool as i32, size)
        };
    }

    /// See [IBuilderConfig::setProfilingVerbosity]
    pub fn set_profiling_verbosity(&mut self, verbosity: ProfilingVerbosity) {
        #[cfg(not(feature = "mock"))]
        unsafe {
            shim::trtx_builder_config_set_profiling_verbosity(self.inner, verbosity as i32)
        };
    }

    /// See [IBuilderConfig::getProfilingVerbosity]
    pub fn profiling_verbosity(&self) -> ProfilingVerbosity {
        if cfg!(not(feature = "mock")) {
            let raw = unsafe { shim::trtx_builder_config_get_profiling_verbosity(self.inner) };
            unsafe { std::mem::transmute::<i32, ProfilingVerbosity>(raw) }
        } else {
            ProfilingVerbosity::kNONE
        }
    }

    #[deprecated = "use profiling_verbosity instead"]
    pub fn get_profiling_verbosity(&self) -> ProfilingVerbosity {
        self.profiling_verbosity()
    }

    /// See [IBuilderConfig::setAvgTimingIterations]
    pub fn set_avg_timing_iterations(&mut self, avg_timing: i32) {
        #[cfg(not(feature = "mock"))]
        unsafe {
            shim::trtx_builder_config_set_avg_timing_iterations(self.inner, avg_timing)
        };
    }

    /// See [IBuilderConfig::getAvgTimingIterations]
    pub fn avg_timing_iterations(&self) -> i32 {
        if cfg!(not(feature = "mock")) {
            unsafe { shim::trtx_builder_config_get_avg_timing_iterations(self.inner) }
        } else {
            0
        }
    }

    #[deprecated = "use avg_timing_iterations instead"]
    pub fn get_avg_timing_iterations(&self) -> i32 {
        self.avg_timing_iterations()
    }

    /// See [IBuilderConfig::setEngineCapability]
    pub fn set_engine_capability(&mut self, capability: EngineCapability) {
        #[cfg(not(feature = "mock"))]
        unsafe {
            shim::trtx_builder_config_set_engine_capability(self.inner, capability as i32)
        };
    }

    /// See [IBuilderConfig::getEngineCapability]
    pub fn engine_capability(&self) -> EngineCapability {
        if cfg!(not(feature = "mock")) {
            let raw = unsafe { shim::trtx_builder_config_get_engine_capability(self.inner) };
            unsafe { std::mem::transmute::<i32, EngineCapability>(raw) }
        } else {
            EngineCapability::kSTANDARD
        }
    }

    #[deprecated = "use engine_capability instead"]
    pub fn get_engine_capability(&self) -> EngineCapability {
        self.engine_capability()
    }

    /// See [IBuilderConfig::setFlags]
    pub fn set_flags(&mut self, flags: u32) {
        #[cfg(not(feature = "mock"))]
        unsafe {
            shim::trtx_builder_config_set_flags(self.inner, flags)
        };
    }

    /// See [IBuilderConfig::getFlags]
    pub fn flags(&self) -> u32 {
        if cfg!(not(feature = "mock")) {
            unsafe { shim::trtx_builder_config_get_flags(self.inner) }
        } else {
            0
        }
    }

    #[deprecated = "use flags instead"]
    pub fn get_flags(&self) -> u32 {
        self.flags()
    }

    /// See [IBuilderConfig::setFlag]
    pub fn set_flag(&mut self, flag: BuilderFlag) {
        #[cfg(not(feature = "mock"))]
        unsafe {
            shim::trtx_builder_config_set_flag(self.inner, flag as i32)
        };
    }

    /// See [IBuilderConfig::clearFlag]
    pub fn clear_flag(&mut self, flag: BuilderFlag) {
        #[cfg(not(feature = "mock"))]
        unsafe {
            shim::trtx_builder_config_clear_flag(self.inner, flag as i32)
        };
    }

    /// See [IBuilderConfig::getFlag]
    pub fn flag(&self, flag: BuilderFlag) -> bool {
        if cfg!(not(feature = "mock")) {
            unsafe { shim::trtx_builder_config_get_flag(self.inner, flag as i32) != 0 }
        } else {
            false
        }
    }

    #[deprecated = "use flag instead"]
    pub fn get_flag(&self, flag: BuilderFlag) -> bool {
        self.flag(flag)
    }

    /// See [IBuilderConfig::setDLACore]
    pub fn set_dla_core(&mut self, dla_core: i32) {
        #[cfg(not(feature = "mock"))]
        unsafe {
            shim::trtx_builder_config_set_dla_core(self.inner, dla_core)
        };
    }

    /// See [IBuilderConfig::getDLACore]
    pub fn dla_core(&self) -> i32 {
        if cfg!(not(feature = "mock")) {
            unsafe { shim::trtx_builder_config_get_dla_core(self.inner) }
        } else {
            0
        }
    }

    #[deprecated = "use dla_core instead"]
    pub fn get_dla_core(&self) -> i32 {
        self.dla_core()
    }

    /// See [IBuilderConfig::setDefaultDeviceType]
    pub fn set_default_device_type(&mut self, device_type: DeviceType) {
        #[cfg(not(feature = "mock"))]
        unsafe {
            shim::trtx_builder_config_set_default_device_type(self.inner, device_type as i32)
        };
    }

    /// See [IBuilderConfig::getDefaultDeviceType]
    pub fn default_device_type(&self) -> DeviceType {
        if cfg!(not(feature = "mock")) {
            let raw = unsafe { shim::trtx_builder_config_get_default_device_type(self.inner) };
            unsafe { std::mem::transmute::<i32, DeviceType>(raw) }
        } else {
            DeviceType::kGPU
        }
    }

    #[deprecated = "use default_device_type instead"]
    pub fn get_default_device_type(&self) -> DeviceType {
        self.default_device_type()
    }

    /// See [IBuilderConfig::reset]
    pub fn reset(&mut self) {
        #[cfg(not(feature = "mock"))]
        unsafe {
            shim::trtx_builder_config_reset(self.inner)
        };
    }

    /// See [IBuilderConfig::getNbOptimizationProfiles]
    pub fn nb_optimization_profiles(&self) -> i32 {
        if cfg!(not(feature = "mock")) {
            unsafe { shim::trtx_builder_config_get_nb_optimization_profiles(self.inner) }
        } else {
            0
        }
    }

    #[deprecated = "use nb_optimization_profiles instead"]
    pub fn get_nb_optimization_profiles(&self) -> i32 {
        self.nb_optimization_profiles()
    }

    /// See [IBuilderConfig::addOptimizationProfile].
    /// Returns the profile index (0-based) on success.
    pub fn add_optimization_profile(
        &mut self,
        profile: &mut OptimizationProfile<'_>,
    ) -> Result<i32> {
        #[cfg(not(feature = "mock"))]
        {
            let idx = unsafe {
                shim::trtx_builder_config_add_optimization_profile(self.inner, profile.inner)
            };
            if idx >= 0 {
                Ok(idx)
            } else {
                Err(Error::Runtime("addOptimizationProfile failed".to_string()))
            }
        }
        #[cfg(feature = "mock")]
        Ok(0)
    }

    /// See [IBuilderConfig::setTacticSources]
    pub fn set_tactic_sources(&mut self, sources: u32) -> crate::Result<()> {
        if cfg!(not(feature = "mock")) {
            let ok = unsafe { shim::trtx_builder_config_set_tactic_sources(self.inner, sources) };
            if ok != 0 {
                Ok(())
            } else {
                Err(crate::Error::FailedToSetProperty(
                    PropertySetAttempt::BuilderConfigTacticSources,
                ))
            }
        } else {
            Ok(())
        }
    }

    /// See [IBuilderConfig::getTacticSources]
    pub fn tactic_sources(&self) -> u32 {
        if cfg!(not(feature = "mock")) {
            unsafe { shim::trtx_builder_config_get_tactic_sources(self.inner) }
        } else {
            0
        }
    }

    #[deprecated = "use tactic_sources instead"]
    pub fn get_tactic_sources(&self) -> u32 {
        self.tactic_sources()
    }

    /// See [IBuilderConfig::getMemoryPoolLimit]
    pub fn memory_pool_limit(&self, pool: MemoryPoolType) -> usize {
        if cfg!(not(feature = "mock")) {
            unsafe { shim::trtx_builder_config_get_memory_pool_limit(self.inner, pool as i32) }
        } else {
            0
        }
    }

    #[deprecated = "use memory_pool_limit instead"]
    pub fn get_memory_pool_limit(&self, pool: MemoryPoolType) -> usize {
        self.memory_pool_limit(pool)
    }

    /// See [IBuilderConfig::setPreviewFeature]
    pub fn set_preview_feature(&mut self, feature: PreviewFeature, enable: bool) {
        #[cfg(not(feature = "mock"))]
        unsafe {
            shim::trtx_builder_config_set_preview_feature(
                self.inner,
                feature as i32,
                enable as i32,
            )
        };
    }

    /// See [IBuilderConfig::getPreviewFeature]
    pub fn preview_feature(&self, feature: PreviewFeature) -> bool {
        if cfg!(not(feature = "mock")) {
            unsafe {
                shim::trtx_builder_config_get_preview_feature(self.inner, feature as i32) != 0
            }
        } else {
            false
        }
    }

    #[deprecated = "use preview_feature instead"]
    pub fn get_preview_feature(&self, feature: PreviewFeature) -> bool {
        self.preview_feature(feature)
    }

    /// See [IBuilderConfig::setBuilderOptimizationLevel]
    pub fn set_builder_optimization_level(&mut self, level: i32) {
        #[cfg(not(feature = "mock"))]
        unsafe {
            shim::trtx_builder_config_set_builder_optimization_level(self.inner, level)
        };
    }

    /// See [IBuilderConfig::getBuilderOptimizationLevel]
    pub fn builder_optimization_level(&mut self) -> i32 {
        if cfg!(not(feature = "mock")) {
            unsafe { shim::trtx_builder_config_get_builder_optimization_level(self.inner) }
        } else {
            0
        }
    }

    #[deprecated = "use builder_optimization_level instead"]
    pub fn get_builder_optimization_level(&mut self) -> i32 {
        self.builder_optimization_level()
    }

    /// See [IBuilderConfig::setHardwareCompatibilityLevel]
    pub fn set_hardware_compatibility_level(&mut self, level: HardwareCompatibilityLevel) {
        #[cfg(not(feature = "mock"))]
        unsafe {
            shim::trtx_builder_config_set_hardware_compatibility_level(self.inner, level as i32)
        };
    }

    /// See [IBuilderConfig::getHardwareCompatibilityLevel]
    pub fn hardware_compatibility_level(&self) -> HardwareCompatibilityLevel {
        let raw = unsafe { shim::trtx_builder_config_get_hardware_compatibility_level(self.inner) };
        unsafe { std::mem::transmute::<i32, HardwareCompatibilityLevel>(raw) }
    }

    #[deprecated = "use hardware_compatibility_level instead"]
    pub fn get_hardware_compatibility_level(&self) -> HardwareCompatibilityLevel {
        self.hardware_compatibility_level()
    }

    /// See [IBuilderConfig::setMaxAuxStreams]
    pub fn set_max_aux_streams(&mut self, nb_streams: i32) {
        #[cfg(not(feature = "mock"))]
        unsafe {
            shim::trtx_builder_config_set_max_aux_streams(self.inner, nb_streams)
        };
    }

    /// See [IBuilderConfig::getMaxAuxStreams]
    pub fn max_aux_streams(&self) -> i32 {
        if cfg!(not(feature = "mock")) {
            unsafe { shim::trtx_builder_config_get_max_aux_streams(self.inner) }
        } else {
            0
        }
    }

    #[deprecated = "use max_aux_streams instead"]
    pub fn get_max_aux_streams(&self) -> i32 {
        self.max_aux_streams()
    }

    /// See [IBuilderConfig::setRuntimePlatform]
    pub fn set_runtime_platform(&mut self, platform: RuntimePlatform) {
        #[cfg(not(feature = "mock"))]
        unsafe {
            shim::trtx_builder_config_set_runtime_platform(self.inner, platform as i32)
        };
    }

    /// See [IBuilderConfig::getRuntimePlatform]
    pub fn runtime_platform(&self) -> RuntimePlatform {
        if cfg!(not(feature = "mock")) {
            let raw = unsafe { shim::trtx_builder_config_get_runtime_platform(self.inner) };
            unsafe { std::mem::transmute::<i32, RuntimePlatform>(raw) }
        } else {
            RuntimePlatform::kSAME_AS_BUILD
        }
    }

    #[deprecated = "use runtime_platform instead"]
    pub fn get_runtime_platform(&self) -> RuntimePlatform {
        self.runtime_platform()
    }

    /// See [IBuilderConfig::setMaxNbTactics]
    pub fn set_max_nb_tactics(&mut self, max_nb_tactics: i32) {
        #[cfg(not(feature = "mock"))]
        unsafe {
            shim::trtx_builder_config_set_max_nb_tactics(self.inner, max_nb_tactics)
        };
    }

    /// See [IBuilderConfig::getMaxNbTactics]
    pub fn max_nb_tactics(&self) -> i32 {
        if cfg!(not(feature = "mock")) {
            unsafe { shim::trtx_builder_config_get_max_nb_tactics(self.inner) }
        } else {
            0
        }
    }

    #[deprecated = "use max_nb_tactics instead"]
    pub fn get_max_nb_tactics(&self) -> i32 {
        self.max_nb_tactics()
    }

    /// See [IBuilderConfig::setTilingOptimizationLevel]
    pub fn set_tiling_optimization_level(
        &mut self,
        level: TilingOptimizationLevel,
    ) -> crate::Result<()> {
        if cfg!(not(feature = "mock")) {
            let ok = unsafe {
                shim::trtx_builder_config_set_tiling_optimization_level(self.inner, level as i32)
            };
            if ok != 0 {
                Ok(())
            } else {
                Err(crate::Error::FailedToSetProperty(
                    PropertySetAttempt::BuilderConfigTilingOptimizationLevel,
                ))
            }
        } else {
            Ok(())
        }
    }

    /// See [IBuilderConfig::getTilingOptimizationLevel]
    pub fn tiling_optimization_level(&self) -> TilingOptimizationLevel {
        if cfg!(not(feature = "mock")) {
            let raw =
                unsafe { shim::trtx_builder_config_get_tiling_optimization_level(self.inner) };
            unsafe { std::mem::transmute::<i32, TilingOptimizationLevel>(raw) }
        } else {
            TilingOptimizationLevel::kNONE
        }
    }

    #[deprecated = "use tiling_optimization_level instead"]
    pub fn get_tiling_optimization_level(&self) -> TilingOptimizationLevel {
        self.tiling_optimization_level()
    }

    /// See [IBuilderConfig::setL2LimitForTiling]
    pub fn set_l2_limit_for_tiling(&mut self, size: i64) -> crate::Result<()> {
        if cfg!(not(feature = "mock")) {
            let ok = unsafe { shim::trtx_builder_config_set_l2_limit_for_tiling(self.inner, size) };
            if ok != 0 {
                Ok(())
            } else {
                Err(crate::Error::FailedToSetProperty(
                    PropertySetAttempt::BuilderConfigL2LimitForTiling,
                ))
            }
        } else {
            Ok(())
        }
    }

    /// See [IBuilderConfig::getL2LimitForTiling]
    pub fn l2_limit_for_tiling(&self) -> i64 {
        if cfg!(not(feature = "mock")) {
            unsafe { shim::trtx_builder_config_get_l2_limit_for_tiling(self.inner) }
        } else {
            0
        }
    }

    #[deprecated = "use l2_limit_for_tiling instead"]
    pub fn get_l2_limit_for_tiling(&self) -> i64 {
        self.l2_limit_for_tiling()
    }

    /// See [IBuilderConfig::setNbComputeCapabilities]
    #[cfg(not(feature = "enterprise"))]
    pub fn set_nb_compute_capabilities(
        &mut self,
        max_nb_compute_capabilities: i32,
    ) -> crate::Result<()> {
        if cfg!(not(feature = "mock")) {
            let ok = unsafe {
                shim::trtx_builder_config_set_nb_compute_capabilities(
                    self.inner,
                    max_nb_compute_capabilities,
                )
            };
            if ok != 0 {
                Ok(())
            } else {
                Err(crate::Error::FailedToSetProperty(
                    PropertySetAttempt::BuilderConfigNbComputeCapabilities,
                ))
            }
        } else {
            Ok(())
        }
    }

    /// See [IBuilderConfig::getNbComputeCapabilities]
    #[cfg(not(feature = "enterprise"))]
    pub fn nb_compute_capabilities(&self) -> i32 {
        if cfg!(not(feature = "mock")) {
            unsafe { shim::trtx_builder_config_get_nb_compute_capabilities(self.inner) }
        } else {
            0
        }
    }

    #[cfg(not(feature = "enterprise"))]
    #[deprecated = "use nb_compute_capabilities instead"]
    pub fn get_nb_compute_capabilities(&self) -> i32 {
        self.nb_compute_capabilities()
    }

    #[cfg(not(feature = "enterprise"))]
    /// See [IBuilderConfig::setComputeCapability]
    pub fn set_compute_capability(
        &mut self,
        compute_capability: ComputeCapability,
        index: i32,
    ) -> crate::Result<()> {
        if cfg!(not(feature = "mock")) {
            let ok = unsafe {
                shim::trtx_builder_config_set_compute_capability(
                    self.inner,
                    compute_capability as i32,
                    index,
                )
            };
            if ok != 0 {
                Ok(())
            } else {
                Err(crate::Error::FailedToSetProperty(
                    PropertySetAttempt::BuilderConfigComputeCapability,
                ))
            }
        } else {
            Ok(())
        }
    }

    #[cfg(not(feature = "enterprise"))]
    /// See [IBuilderConfig::getComputeCapability]
    pub fn compute_capability(&self, index: i32) -> ComputeCapability {
        if cfg!(not(feature = "mock")) {
            let raw =
                unsafe { shim::trtx_builder_config_get_compute_capability(self.inner, index) };
            unsafe { std::mem::transmute::<i32, ComputeCapability>(raw) }
        } else {
            ComputeCapability::kNONE
        }
    }

    #[cfg(not(feature = "enterprise"))]
    #[deprecated = "use compute_capability instead"]
    pub fn get_compute_capability(&self, index: i32) -> ComputeCapability {
        self.compute_capability(index)
    }
}

impl Drop for BuilderConfig<'_> {
    fn drop(&mut self) {
        if !self.inner.is_null() {
            unsafe { shim::trtx_builder_config_destroy(self.inner) };
            self.inner = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
#[cfg(not(feature = "mock"))]
mod tests {
    use crate::builder::MemoryPoolType;
    use crate::interfaces::MonitorProgress;
    use crate::{Builder, DataType, Logger, NetworkDefinition};
    use std::ops::ControlFlow;
    use std::sync::atomic::{AtomicU32, Ordering};

    const NUM_LAYERS: usize = 40;

    /// Progress monitor that writes to stdout and cancels the build after a few steps.
    struct StdoutProgressMonitor {
        step_count: AtomicU32,
        cancel_after: u32,
    }

    impl StdoutProgressMonitor {
        fn new(cancel_after: u32) -> Self {
            Self {
                step_count: AtomicU32::new(0),
                cancel_after,
            }
        }
    }

    impl MonitorProgress for StdoutProgressMonitor {
        fn phase_start(&self, phase_name: &str, parent_phase: Option<&str>, num_steps: i32) {
            println!(
                "[progress] phase_start phase={:?} parent={:?} num_steps={}",
                phase_name, parent_phase, num_steps
            );
        }

        fn step_complete(&self, phase_name: &str, step: i32) -> ControlFlow<()> {
            let n = self.step_count.fetch_add(1, Ordering::SeqCst);
            println!(
                "[progress] step_complete phase={:?} step={}",
                phase_name, step
            );
            if n + 1 >= self.cancel_after {
                println!("[progress] cancel requested after {} steps", n + 1);
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        }

        fn phase_finish(&self, phase_name: &str) {
            println!("[progress] phase_finish phase={:?}", phase_name);
        }
    }

    /// Build a network with many repeated identity layers, each named.
    fn build_heavy_network(logger: &Logger) -> crate::Result<(Builder<'_>, NetworkDefinition<'_>)> {
        let mut builder = Builder::new(logger)?;
        let mut network = builder.create_network(0)?;

        let mut tensor = network.add_input("input", DataType::kFLOAT, &[1, 4])?;
        for i in 0..NUM_LAYERS {
            let mut layer = network.add_identity(&tensor)?;
            layer.set_name(&mut network, &format!("layer_{}", i))?;
            tensor = layer.output(&network, 0)?;
        }
        tensor.set_name(&mut network, "output")?;
        network.mark_output(&tensor);

        Ok((builder, network))
    }

    #[test]
    fn set_progress_monitor_cancel_build() {
        let logger = Logger::stderr().expect("logger");
        let (mut builder, mut network) = build_heavy_network(&logger).expect("build network");

        let mut config = builder.create_config().expect("config");
        config.set_memory_pool_limit(MemoryPoolType::kWORKSPACE, 1 << 24);

        let monitor = Box::new(StdoutProgressMonitor::new(3));
        config.set_progress_monitor(monitor).unwrap();

        let result = builder.build_serialized_network(&mut network, &mut config);

        assert!(
            result.is_err(),
            "build should fail (cancelled by progress monitor)"
        );
    }

    #[test]
    fn set_progress_monitor_progress_to_stdout() {
        let logger = Logger::stderr().expect("logger");
        let (mut builder, mut network) = build_heavy_network(&logger).expect("build network");

        let mut config = builder.create_config().expect("config");
        config.set_memory_pool_limit(MemoryPoolType::kWORKSPACE, 1 << 24);

        let monitor = Box::new(StdoutProgressMonitor::new(10000));
        config.set_progress_monitor(monitor).unwrap();

        let result = builder.build_serialized_network(&mut network, &mut config);

        assert!(result.is_ok(), "build should succeed when not cancelling");
    }
}
