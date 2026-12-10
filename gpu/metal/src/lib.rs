//! Native macOS Apple Silicon Metal backend (`reims-vgpu-metal`) for `reims-vgpu`.
//!
//! Implements [`reims_vgpu_vulkan::core::platform::Platform`] directly over Apple's
//! `Metal.framework` and presents frames straight to AppKit's `CAMetalLayer`, removing
//! `metal2vulkan`, Mesa `KosmicKrisp`, and `vulkan-loader` from the macOS rendering path.

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(unused_must_use)]

pub mod blit;
pub mod command;
pub mod compute;
pub mod descriptor;
pub mod device;
pub mod event;
pub mod function_table;
pub mod icb;
pub mod objc_util;
pub mod present;
pub mod rate_map;
pub mod render;
pub mod resource;
mod shaders;

use std::sync::OnceLock;
use std::time::Duration;

use reims_vgpu_vulkan::core::platform::os::Threads;
use reims_vgpu_vulkan::core::platform::os::vm::HostVm;
use reims_vgpu_vulkan::core::platform::types::MtlSize;
use reims_vgpu_vulkan::core::platform::values::{RateMapDesc, TextureDesc};
use reims_vgpu_vulkan::core::platform::{Handle as _, Platform};
use reims_vgpu_vulkan::core::raise::{OnFault, RaiseResult};
use reims_vgpu_vulkan::os::{OsClock, OsThreads, OsVm, install_process_services};

use self::blit::MetalBlitEncoder;
use self::command::{MetalCommandBuffer, MetalCommandQueue};
use self::compute::MetalComputeEncoder;
use self::descriptor::{MetalRenderPassDescriptor, MetalTextureDescriptor};
use self::device::MetalDevice;
use self::event::{MetalSharedEvent, MetalSharedEventListener};
use self::function_table::MetalVisibleFunctionTable;
use self::icb::{MetalIcb, MetalIndirectComputeCommand, MetalIndirectRenderCommand};
use self::rate_map::{MetalRateMap, MetalRateMapDescriptor, MetalRateMapLayerDescriptor};
use self::render::MetalRenderEncoder;
use self::resource::{
    MetalBuffer, MetalComputePipeline, MetalDepthStencilState, MetalDynamicLibrary, MetalEvent,
    MetalFence, MetalFunction, MetalFunctionHandle, MetalHeap, MetalLibrary, MetalRenderPipeline,
    MetalSamplerState, MetalSharedTextureHandle, MetalTexture,
};

/// Native macOS Metal implementation of [`Platform`].
pub struct MetalPlatform {
    vm: OsVm,
    clock: OsClock,
    threads: OsThreads,
    device: OnceLock<Option<MetalDevice>>,
}

impl MetalPlatform {
    /// Creates the process's native Metal platform and installs macOS autorelease pool services.
    pub fn new() -> Self {
        install_process_services();
        Self {
            vm: OsVm::new(),
            clock: OsClock::new(),
            threads: OsThreads::new(),
            device: OnceLock::new(),
        }
    }

    /// Returns the system default [`MetalDevice`], opening it lazily on first call.
    pub fn system_default_device(&self) -> Option<MetalDevice> {
        self.device
            .get_or_init(MetalDevice::system_default)
            .as_ref()
            .map(MetalDevice::clone_ref)
    }

    /// Waits for any in-flight Metal command buffers to settle before shutdown.
    pub fn let_go_of_device(&self, bound: Duration) -> Result<(), String> {
        if let Some(Some(dev)) = self.device.get() {
            let mut noop = |_: usize| {};
            let _ = dev.tracker().settle(
                reims_vgpu_vulkan::core::platform::device::SettleBounds {
                    quiet: bound,
                    ceiling: bound,
                    notice: bound,
                },
                &mut noop,
            )?;
        }
        Ok(())
    }
}

impl Default for MetalPlatform {
    fn default() -> Self {
        Self::new()
    }
}

impl Platform for MetalPlatform {
    type Device = MetalDevice;
    type CommandQueue = MetalCommandQueue;
    type CommandBuffer = MetalCommandBuffer;
    type BlitEncoder = MetalBlitEncoder;
    type ComputeEncoder = MetalComputeEncoder;
    type RenderEncoder = MetalRenderEncoder;
    type Buffer = MetalBuffer;
    type Texture = MetalTexture;
    type Heap = MetalHeap;
    type SamplerState = MetalSamplerState;
    type DepthStencilState = MetalDepthStencilState;
    type Fence = MetalFence;
    type Event = MetalEvent;
    type SharedEvent = MetalSharedEvent;
    type SharedEventListener = MetalSharedEventListener;
    type SharedTextureHandle = MetalSharedTextureHandle;
    type Library = MetalLibrary;
    type Function = MetalFunction;
    type ComputePipeline = MetalComputePipeline;
    type FunctionHandle = MetalFunctionHandle;
    type VisibleFunctionTable = MetalVisibleFunctionTable;
    type DynamicLibrary = MetalDynamicLibrary;
    type RenderPipeline = MetalRenderPipeline;
    type RateMap = MetalRateMap;
    type Icb = MetalIcb;
    type IndirectRenderCommand<'a> = MetalIndirectRenderCommand<'a>;
    type IndirectComputeCommand<'a> = MetalIndirectComputeCommand<'a>;

    type TextureDescriptor = MetalTextureDescriptor;
    type RenderPassDescriptor = MetalRenderPassDescriptor;
    type RateMapDescriptor = MetalRateMapDescriptor;
    type RateMapLayerDescriptor = MetalRateMapLayerDescriptor;

    type Clock = OsClock;
    type DispatchVariant = ();

    fn new_render_pass_descriptor(&self) -> Self::RenderPassDescriptor {
        MetalRenderPassDescriptor::new_owned()
    }

    fn new_shared_event_listener(&self) -> Self::SharedEventListener {
        MetalSharedEventListener::new_default()
    }

    fn render_pass_descriptor(&self) -> Self::RenderPassDescriptor {
        MetalRenderPassDescriptor::new_autoreleased()
    }

    fn texture_2d_descriptor(
        &self,
        on: OnFault,
        pixel_format: u64,
        width: u64,
        height: u64,
        mipmapped: bool,
    ) -> RaiseResult<Self::TextureDescriptor> {
        MetalTextureDescriptor::texture_2d(on, pixel_format, width, height, mipmapped)
    }

    fn new_rate_map_layer(
        &self,
        on: OnFault,
        sample_count: MtlSize,
    ) -> RaiseResult<Option<Self::RateMapLayerDescriptor>> {
        MetalRateMapLayerDescriptor::new_with_sample_count(on, sample_count)
    }

    fn texture_descriptor(&self, desc: &TextureDesc) -> Self::TextureDescriptor {
        MetalTextureDescriptor::from_desc(desc)
    }

    fn rate_map_descriptor(&self, desc: &RateMapDesc) -> Self::RateMapDescriptor {
        MetalRateMapDescriptor::from_desc(desc)
    }

    fn open_device(&self, registry_id: u64) -> Option<Self::Device> {
        let dev = self.system_default_device()?;
        if registry_id == 0 || dev.registry_id() == registry_id {
            Some(dev)
        } else {
            None
        }
    }

    fn vm(&self) -> &dyn HostVm {
        &self.vm
    }

    fn clock(&self) -> &Self::Clock {
        &self.clock
    }

    fn threads(&self) -> &dyn Threads {
        &self.threads
    }

    fn quiesce(&self, bound: Duration) -> bool {
        self.let_go_of_device(bound).is_ok()
    }
}
