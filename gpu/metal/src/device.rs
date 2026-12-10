//! `MTLDevice` wrapper and full `GpuDevice<MetalPlatform>` implementation for Apple Silicon.

#![allow(unsafe_code)]

use std::ffi::{CStr, c_char, c_void};
use std::sync::{Arc, OnceLock};

use block2::RcBlock;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyObject, Bool, Sel};
use objc2::{msg_send, sel};
use objc2_metal::{MTLCreateSystemDefaultDevice, MTLSize, MTLSizeAndAlign};
use parking_lot::Mutex;

use reims_vgpu_vulkan::core::host::HostPtr;
use reims_vgpu_vulkan::core::platform::caps::{
    COUNTER_SAMPLING_POINTS, DeviceCaps, FAMILIES, FEATURE_SETS, Flags, FormatAnswers,
    HEAP_QUERY_OPTIONS, IdentityCaps, IdentityFlags, IdentitySizes, LARGEST_COUNT_ASKED,
    LINEAR_ALIGNMENT_FORMAT, Limits, PRIMITIVE_TYPE_COUNT, SAMPLE_COUNTS, SDK_FAMILIES,
    SDK_PIXEL_FORMATS, SPARSE_PAGE_SIZES, SPARSE_SAMPLE_COUNTS, TEXTURE_BUFFER_FORMATS,
    WRITE_ROUNDING_MODES,
};
use reims_vgpu_vulkan::core::platform::device::{
    GpuDevice, NoCopyDeallocator, SettleBounds, Settled,
};
use reims_vgpu_vulkan::core::platform::types::{
    ArgumentKind, ArgumentLayout, ArgumentMember, NsErrorText, PixelFormatInfo, SizeAndAlign,
    TextureLevelInfo, TextureLevelQuery,
};
use reims_vgpu_vulkan::core::platform::values::{
    ArgumentDesc, BufferDesc, ColorAttachmentDesc, DepthStencilDesc, FullComputePipelineDesc,
    FullMeshRenderPipelineDesc, FullRenderPipelineDesc, HeapDesc, HeapMade, IcbDesc,
    LinkedFunctionsDesc, OptionSet, RenderPipelineDesc, SamplerDesc, StageInputDesc, StencilDesc,
    VertexDesc,
};
use reims_vgpu_vulkan::core::platform::{Handle, HostRange, ObjId};
use reims_vgpu_vulkan::core::raise::{OnFault, RaiseResult};
use reims_vgpu_vulkan::core::rt::enter_ours;

use crate::MetalPlatform;
use crate::command::{InFlightTracker, MetalCommandQueue};
use crate::descriptor::MetalTextureDescriptor;
use crate::event::MetalSharedEvent;
use crate::icb::MetalIcb;
use crate::objc_util::{
    ObjHandle, dispatch_data_from_bytes, from_mtl_size, from_size_and_align, get_class,
    ns_array_from_ptrs, ns_error_to_text, ns_string, ns_string_to_rust, responds, send_get,
    send_raise, send_return, to_mtl_size, unreachable_class,
};
use crate::rate_map::{MetalRateMap, MetalRateMapDescriptor};
use crate::resource::{
    HeapDeallocGuard, MetalBuffer, MetalComputePipeline, MetalDepthStencilState,
    MetalDynamicLibrary, MetalEvent, MetalFence, MetalFunction, MetalHeap, MetalLibrary,
    MetalRenderPipeline, MetalSamplerState, MetalSharedTextureHandle, MetalTexture,
};
use crate::shaders;

// ---- Metal C SPI functions (verified on Apple Silicon macOS 27.2.1) ----

#[repr(C)]
struct RawPixelFormatInfo {
    name: *const c_char,
    flags: u64,
    cast_class: u64,
    block_bytes: u64,
    block_width: u64,
    block_height: u64,
    block_depth: u64,
}

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLPixelFormatGetInfoForDevice(device: *mut AnyObject, format: u64) -> RawPixelFormatInfo;
    fn MTLGetTextureLevelInfoForDeviceWithOptions(
        device: *mut AnyObject,
        pixel_format: u64,
        width: u64,
        height: u64,
        depth: u64,
        array_length: u64,
        options: u64,
        flags: u64,
    ) -> TextureLevelInfo;
}

/// Shared state for a native `id<MTLDevice>`.
struct MetalDeviceInner {
    obj: ObjHandle,
    caps: OnceLock<Arc<DeviceCaps>>,
    shaders: OnceLock<Result<Option<MetalLibrary>, NsErrorText>>,
    readback_queue: OnceLock<Option<ObjHandle>>,
    tracker: Arc<InFlightTracker>,
}

impl std::fmt::Debug for MetalDeviceInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalDevice")
            .field("id", &self.obj.id())
            .finish()
    }
}

/// Native macOS `id<MTLDevice>` handle.
#[derive(Debug)]
pub struct MetalDevice {
    inner: Arc<MetalDeviceInner>,
}

impl MetalDevice {
    /// Opens the system default `MTLDevice` (`MTLCreateSystemDefaultDevice()`).
    pub fn system_default() -> Option<Self> {
        let dev = send_get("MTLCreateSystemDefaultDevice()", MTLCreateSystemDefaultDevice)?;
        // SAFETY: `ProtocolObject<dyn MTLDevice>` is layout-compatible with `AnyObject`.
        let raw: Retained<AnyObject> = unsafe { Retained::cast_unchecked(dev) };
        let device = Self {
            inner: Arc::new(MetalDeviceInner {
                obj: ObjHandle::from_retained(raw),
                caps: OnceLock::new(),
                shaders: OnceLock::new(),
                readback_queue: OnceLock::new(),
                tracker: InFlightTracker::new(),
            }),
        };
        device.allow_foreign_libraries();
        log::info!(
            target: "reims_vgpu_metal",
            "opened native Metal device: {} (registry_id={:#x})",
            device.caps().name.as_deref().unwrap_or("<unnamed>"),
            device.registry_id()
        );
        Some(device)
    }

    /// Borrows the underlying `id<MTLDevice>` Objective-C object.
    #[inline]
    pub fn as_obj(&self) -> &AnyObject {
        self.inner.obj.as_obj()
    }

    /// Raw pointer to the underlying `id<MTLDevice>`.
    #[inline]
    pub fn as_ptr(&self) -> *mut AnyObject {
        self.inner.obj.as_ptr()
    }

    /// Device `registryID`.
    pub fn registry_id(&self) -> u64 {
        send_get("registryID", || unsafe {
            msg_send![self.as_obj(), registryID]
        })
    }

    /// Shared in-flight command buffer tracker for `settle` and `wait_idle`.
    pub(crate) fn tracker(&self) -> Arc<InFlightTracker> {
        Arc::clone(&self.inner.tracker)
    }

    /// Lazily-created command queue for Private texture CPU readbacks (`read_pixels`).
    pub(crate) fn readback_queue(&self) -> Option<ObjHandle> {
        self.inner
            .readback_queue
            .get_or_init(|| {
                let q: Option<Retained<AnyObject>> =
                    send_get("newCommandQueue", || unsafe {
                        msg_send![self.as_obj(), newCommandQueue]
                    });
                q.map(ObjHandle::from_retained)
            })
            .as_ref()
            .map(ObjHandle::clone_ref)
    }

    /// Queries `minimumLinearTextureAlignmentForPixelFormat:` safely (only for uncompressed
    /// color formats that Metal accepts without asserting; returns 0 otherwise).
    pub(crate) fn safe_min_linear_alignment(&self, format: u64) -> u64 {
        if !TEXTURE_BUFFER_FORMATS.contains(&format) {
            // Also check packed/XR10 color formats that Metal supports as linear buffer textures.
            let extra = matches!(format, 45 | 46 | 47 | 48 | 95 | 96 | 97 | 98 | 99 | 550 | 551);
            if !extra {
                return 0;
            }
        }
        send_return("minimumLinearTextureAlignmentForPixelFormat:", || unsafe {
            msg_send![
                self.as_obj(),
                minimumLinearTextureAlignmentForPixelFormat: format
            ]
        })
        .unwrap_or(0)
    }
}

impl Handle for MetalDevice {
    fn clone_ref(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }

    fn id(&self) -> ObjId {
        self.inner.obj.id()
    }
}

// ---- Query helpers for `DeviceCaps` and `IdentityCaps` ----

fn query_u64(dev: &AnyObject, s: Sel, name: &'static str) -> u64 {
    if !responds(dev, s) {
        return 0;
    }
    send_get(name, || unsafe {
        let f: unsafe extern "C" fn(*mut AnyObject, Sel) -> u64 =
            std::mem::transmute(objc2::ffi::objc_msgSend as *const c_void);
        f((dev as *const AnyObject).cast_mut(), s)
    })
}

fn query_u64_opt(dev: &AnyObject, s: Sel, name: &'static str) -> Option<u64> {
    responds(dev, s).then(|| query_u64(dev, s, name))
}

fn query_bool(dev: &AnyObject, s: Sel, name: &'static str) -> bool {
    if !responds(dev, s) {
        return false;
    }
    send_get(name, || unsafe {
        let f: unsafe extern "C" fn(*mut AnyObject, Sel) -> Bool =
            std::mem::transmute(objc2::ffi::objc_msgSend as *const c_void);
        f((dev as *const AnyObject).cast_mut(), s).as_bool()
    })
}

fn query_bool_opt(dev: &AnyObject, s: Sel, name: &'static str) -> Option<bool> {
    responds(dev, s).then(|| query_bool(dev, s, name))
}

fn read_device_caps(dev: &AnyObject) -> DeviceCaps {
    let name = autoreleasepool(|_| {
        let p: *mut AnyObject = send_get("name", || unsafe { msg_send![dev, name] });
        unsafe { ns_string_to_rust(p) }
    });
    let registry_id: u64 = send_get("registryID", || unsafe { msg_send![dev, registryID] });
    let gpu_core_count = query_u64_opt(dev, sel!(gpuCoreCount), "gpuCoreCount");
    let max_threads_per_threadgroup = from_mtl_size(send_get("maxThreadsPerThreadgroup", || unsafe {
        msg_send![dev, maxThreadsPerThreadgroup]
    }));
    let max_vertex_amplification_count = query_u64(
        dev,
        sel!(maxVertexAmplificationCount),
        "maxVertexAmplificationCount",
    );

    let limits = Limits {
        device_linear_texture_alignment_bytes: query_u64(
            dev,
            sel!(deviceLinearTextureAlignmentBytes),
            "deviceLinearTextureAlignmentBytes",
        ),
        iosurface_read_only_texture_alignment_bytes: query_u64(
            dev,
            sel!(iosurfaceReadOnlyTextureAlignmentBytes),
            "iosurfaceReadOnlyTextureAlignmentBytes",
        ),
        iosurface_texture_alignment_bytes: query_u64(
            dev,
            sel!(iosurfaceTextureAlignmentBytes),
            "iosurfaceTextureAlignmentBytes",
        ),
        linear_texture_alignment_bytes: query_u64(
            dev,
            sel!(linearTextureAlignmentBytes),
            "linearTextureAlignmentBytes",
        ),
        max_compute_buffers: query_u64(dev, sel!(maxComputeBuffers), "maxComputeBuffers"),
        max_compute_local_memory_sizes: query_u64(
            dev,
            sel!(maxComputeLocalMemorySizes),
            "maxComputeLocalMemorySizes",
        ),
        max_compute_samplers: query_u64(dev, sel!(maxComputeSamplers), "maxComputeSamplers"),
        max_compute_textures: query_u64(dev, sel!(maxComputeTextures), "maxComputeTextures"),
        max_compute_threadgroup_memory: query_u64(
            dev,
            sel!(maxComputeThreadgroupMemory),
            "maxComputeThreadgroupMemory",
        ),
        max_compute_threadgroup_memory_alignment_bytes: query_u64(
            dev,
            sel!(maxComputeThreadgroupMemoryAlignmentBytes),
            "maxComputeThreadgroupMemoryAlignmentBytes",
        ),
        max_fragment_buffers: query_u64(dev, sel!(maxFragmentBuffers), "maxFragmentBuffers"),
        max_fragment_samplers: query_u64(dev, sel!(maxFragmentSamplers), "maxFragmentSamplers"),
        max_fragment_textures: query_u64(dev, sel!(maxFragmentTextures), "maxFragmentTextures"),
        max_predicated_nesting_depth: query_u64(
            dev,
            sel!(maxPredicatedNestingDepth),
            "maxPredicatedNestingDepth",
        ),
        max_rasterization_rate_layer_count: query_u64(
            dev,
            sel!(maxRasterizationRateLayerCount),
            "maxRasterizationRateLayerCount",
        ),
        max_texture_height_2d: query_u64(dev, sel!(maxTextureHeight2D), "maxTextureHeight2D"),
        max_texture_layers: query_u64(dev, sel!(maxTextureLayers), "maxTextureLayers"),
        max_texture_width_2d: query_u64(dev, sel!(maxTextureWidth2D), "maxTextureWidth2D"),
        max_threadgroup_memory_length: query_u64(
            dev,
            sel!(maxThreadgroupMemoryLength),
            "maxThreadgroupMemoryLength",
        ),
        max_tile_buffers: query_u64(dev, sel!(maxTileBuffers), "maxTileBuffers"),
        max_tile_samplers: query_u64(dev, sel!(maxTileSamplers), "maxTileSamplers"),
        max_tile_textures: query_u64(dev, sel!(maxTileTextures), "maxTileTextures"),
        max_total_compute_threads_per_threadgroup: query_u64(
            dev,
            sel!(maxTotalComputeThreadsPerThreadgroup),
            "maxTotalComputeThreadsPerThreadgroup",
        ),
        max_vertex_buffers: query_u64(dev, sel!(maxVertexBuffers), "maxVertexBuffers"),
        max_vertex_samplers: query_u64(dev, sel!(maxVertexSamplers), "maxVertexSamplers"),
        max_vertex_textures: query_u64(dev, sel!(maxVertexTextures), "maxVertexTextures"),
        max_viewport_count: query_u64(dev, sel!(maxViewportCount), "maxViewportCount"),
    };

    let flags = Flags {
        are_raster_order_groups_supported: query_bool(
            dev,
            sel!(areRasterOrderGroupsSupported),
            "areRasterOrderGroupsSupported",
        ),
        is_depth24_stencil8_pixel_format_supported: query_bool(
            dev,
            sel!(isDepth24Stencil8PixelFormatSupported),
            "isDepth24Stencil8PixelFormatSupported",
        ),
        is_framebuffer_read_supported: query_bool(
            dev,
            sel!(isFramebufferReadSupported),
            "isFramebufferReadSupported",
        ),
        is_large_mrt_supported: query_bool(dev, sel!(isLargeMRTSupported), "isLargeMRTSupported"),
        is_rgb10a2_gamma_supported: query_bool(
            dev,
            sel!(isRGB10A2GammaSupported),
            "isRGB10A2GammaSupported",
        ),
        supports_buffer_with_address_ranges: query_bool(
            dev,
            sel!(supportsBufferWithAddressRanges),
            "supportsBufferWithAddressRanges",
        ),
        supports_buffer_with_iosurface: query_bool(
            dev,
            sel!(supportsBufferWithIOSurface),
            "supportsBufferWithIOSurface",
        ),
        supports_command_buffer_jump: query_bool(
            dev,
            sel!(supportsCommandBufferJump),
            "supportsCommandBufferJump",
        ),
        supports_compute_compressed_texture_write: query_bool(
            dev,
            sel!(supportsComputeCompressedTextureWrite),
            "supportsComputeCompressedTextureWrite",
        ),
        supports_conditional_load_store: query_bool(
            dev,
            sel!(supportsConditionalLoadStore),
            "supportsConditionalLoadStore",
        ),
        supports_dynamic_attribute_stride: query_bool(
            dev,
            sel!(supportsDynamicAttributeStride),
            "supportsDynamicAttributeStride",
        ),
        supports_extended_xr10_formats: query_bool(
            dev,
            sel!(supportsExtendedXR10Formats),
            "supportsExtendedXR10Formats",
        ),
        supports_float16_bcubic_filtering: query_bool(
            dev,
            sel!(supportsFloat16BCubicFiltering),
            "supportsFloat16BCubicFiltering",
        ),
        supports_heap_with_address_ranges: query_bool(
            dev,
            sel!(supportsHeapWithAddressRanges),
            "supportsHeapWithAddressRanges",
        ),
        supports_image_blocks: query_bool(dev, sel!(supportsImageBlocks), "supportsImageBlocks"),
        supports_memory_order_atomics: query_bool(
            dev,
            sel!(supportsMemoryOrderAtomics),
            "supportsMemoryOrderAtomics",
        ),
        supports_native_hardware_fp16: query_bool(
            dev,
            sel!(supportsNativeHardwareFP16),
            "supportsNativeHardwareFP16",
        ),
        supports_non_square_tile_shaders: query_bool(
            dev,
            sel!(supportsNonSquareTileShaders),
            "supportsNonSquareTileShaders",
        ),
        supports_programmable_sample_positions: query_bool(
            dev,
            sel!(supportsProgrammableSamplePositions),
            "supportsProgrammableSamplePositions",
        ),
        supports_resource_detach_backing: query_bool(
            dev,
            sel!(supportsResourceDetachBacking),
            "supportsResourceDetachBacking",
        ),
        supports_shared_texture_handles: query_bool(
            dev,
            sel!(supportsSharedTextureHandles),
            "supportsSharedTextureHandles",
        ),
        supports_simd_reduction: query_bool(
            dev,
            sel!(supportsSIMDReduction),
            "supportsSIMDReduction",
        ),
        supports_simd_shuffle_and_fill: query_bool(
            dev,
            sel!(supportsSIMDShuffleAndFill),
            "supportsSIMDShuffleAndFill",
        ),
        supports_texture_2d_multisample_array: query_bool(
            dev,
            sel!(supportsTexture2DMultisampleArray),
            "supportsTexture2DMultisampleArray",
        ),
        supports_tile_shaders: query_bool(dev, sel!(supportsTileShaders), "supportsTileShaders"),
    };

    let sample_counts = SAMPLE_COUNTS.map(|sc| {
        send_return("supportsTextureSampleCount:", || {
            let b: Bool = unsafe { msg_send![dev, supportsTextureSampleCount: sc] };
            b.as_bool()
        })
    });

    let primitive_types = std::array::from_fn(|i| {
        let pt = i as u64;
        if !responds(dev, sel!(supportsPrimitiveType:)) {
            return Ok(pt < PRIMITIVE_TYPE_COUNT);
        }
        send_return("supportsPrimitiveType:", || {
            let b: Bool = unsafe { msg_send![dev, supportsPrimitiveType: pt] };
            b.as_bool()
        })
    });

    let families = FAMILIES.map(|fam| {
        send_return("supportsFamily:", || {
            let b: Bool = unsafe { msg_send![dev, supportsFamily: fam] };
            b.as_bool()
        })
    });

    let write_rounding_modes = WRITE_ROUNDING_MODES.map(|mode| {
        if !responds(dev, sel!(supportsTextureWriteRoundingMode:)) {
            return Ok(false);
        }
        send_return("supportsTextureWriteRoundingMode:", || {
            let b: Bool = unsafe { msg_send![dev, supportsTextureWriteRoundingMode: mode] };
            b.as_bool()
        })
    });

    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as u64;
    let heap_buffer_page_private = send_return("heapBufferSizeAndAlignWithLength:options:", || {
        let sa: MTLSizeAndAlign = unsafe {
            msg_send![
                dev,
                heapBufferSizeAndAlignWithLength: page_size,
                options: HEAP_QUERY_OPTIONS
            ]
        };
        from_size_and_align(sa)
    });

    let min_linear_alignment_bgra8 =
        send_return("minimumLinearTextureAlignmentForPixelFormat:", || unsafe {
            msg_send![
                dev,
                minimumLinearTextureAlignmentForPixelFormat: LINEAR_ALIGNMENT_FORMAT
            ]
        });

    DeviceCaps {
        name,
        registry_id,
        gpu_core_count,
        max_threads_per_threadgroup,
        max_vertex_amplification_count,
        limits,
        flags,
        sample_counts,
        primitive_types,
        families,
        write_rounding_modes,
        heap_buffer_page_private,
        min_linear_alignment_bgra8,
    }
}

fn read_identity_caps(dev: &AnyObject) -> IdentityCaps {
    let families = SDK_FAMILIES.map(|fam| {
        send_return("supportsFamily:", || {
            let b: Bool = unsafe { msg_send![dev, supportsFamily: fam] };
            b.as_bool()
        })
        .ok()
    });

    let feature_sets = FEATURE_SETS.map(|fs| {
        if !responds(dev, sel!(supportsFeatureSet:)) {
            return None;
        }
        send_return("supportsFeatureSet:", || {
            let b: Bool = unsafe { msg_send![dev, supportsFeatureSet: fs] };
            b.as_bool()
        })
        .ok()
    });

    let counter_sampling = COUNTER_SAMPLING_POINTS.map(|pt| {
        send_return("supportsCounterSampling:", || {
            let b: Bool = unsafe { msg_send![dev, supportsCounterSampling: pt] };
            b.as_bool()
        })
        .ok()
    });

    let architecture_name = autoreleasepool(|_| {
        if !responds(dev, sel!(architecture)) {
            return None;
        }
        let arch: Option<Retained<AnyObject>> =
            send_get("architecture", || unsafe { msg_send![dev, architecture] });
        let arch = arch?;
        let name_ptr: *mut AnyObject = send_get("name", || unsafe { msg_send![&*arch, name] });
        unsafe { ns_string_to_rust(name_ptr) }
    });

    let has_sparse_query = responds(
        dev,
        sel!(sparseTileSizeWithTextureType:pixelFormat:sampleCount:sparsePageSize:),
    );
    let mut formats = Vec::with_capacity(SDK_PIXEL_FORMATS.len());
    for &fmt in &SDK_PIXEL_FORMATS {
        let is_tb = TEXTURE_BUFFER_FORMATS.contains(&fmt);
        let texture_buffer_alignment = if is_tb {
            send_return("minimumTextureBufferAlignmentForPixelFormat:", || unsafe {
                msg_send![dev, minimumTextureBufferAlignmentForPixelFormat: fmt]
            })
            .ok()
        } else {
            None
        };
        let linear_alignment = if is_tb {
            send_return("minimumLinearTextureAlignmentForPixelFormat:", || unsafe {
                msg_send![dev, minimumLinearTextureAlignmentForPixelFormat: fmt]
            })
            .ok()
        } else {
            None
        };
        let sparse_tiles = if has_sparse_query {
            let mut tiles = [[0u64; 3]; 9];
            let mut ok = true;
            for (si, &sc) in SPARSE_SAMPLE_COUNTS.iter().enumerate() {
                for (pi, &ps) in SPARSE_PAGE_SIZES.iter().enumerate() {
                    match send_return(
                        "sparseTileSizeWithTextureType:pixelFormat:sampleCount:sparsePageSize:",
                        || {
                            let sz: MTLSize = unsafe {
                                msg_send![
                                    dev,
                                    sparseTileSizeWithTextureType: 2u64,
                                    pixelFormat: fmt,
                                    sampleCount: sc,
                                    sparsePageSize: ps
                                ]
                            };
                            [sz.width as u64, sz.height as u64, sz.depth as u64]
                        },
                    ) {
                        Ok(t) => tiles[si * 3 + pi] = t,
                        Err(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    break;
                }
            }
            ok.then_some(tiles)
        } else {
            None
        };
        formats.push(FormatAnswers {
            format: fmt,
            texture_buffer_alignment,
            linear_alignment,
            sparse_tiles,
        });
    }

    let largest_va = (1..=LARGEST_COUNT_ASKED)
        .filter(|&n| {
            send_return("supportsVertexAmplificationCount:", || {
                let b: Bool = unsafe { msg_send![dev, supportsVertexAmplificationCount: n] };
                b.as_bool()
            })
            .unwrap_or(false)
        })
        .max()
        .unwrap_or(1);

    let largest_rm = (1..=LARGEST_COUNT_ASKED)
        .filter(|&n| {
            send_return("supportsRasterizationRateMapWithLayerCount:", || {
                let b: Bool =
                    unsafe { msg_send![dev, supportsRasterizationRateMapWithLayerCount: n] };
                b.as_bool()
            })
            .unwrap_or(false)
        })
        .max()
        .unwrap_or(0);

    let sizes = IdentitySizes {
        recommended_max_working_set_size: query_u64_opt(
            dev,
            sel!(recommendedMaxWorkingSetSize),
            "recommendedMaxWorkingSetSize",
        ),
        location: query_u64_opt(dev, sel!(location), "location"),
        location_number: query_u64_opt(dev, sel!(locationNumber), "locationNumber"),
        max_transfer_rate: query_u64_opt(dev, sel!(maxTransferRate), "maxTransferRate"),
        peer_group_id: query_u64_opt(dev, sel!(peerGroupID), "peerGroupID"),
        peer_index: query_u64_opt(dev, sel!(peerIndex), "peerIndex"),
        peer_count: query_u64_opt(dev, sel!(peerCount), "peerCount"),
        max_buffer_length: query_u64_opt(dev, sel!(maxBufferLength), "maxBufferLength"),
        max_argument_buffer_sampler_count: query_u64_opt(
            dev,
            sel!(maxArgumentBufferSamplerCount),
            "maxArgumentBufferSamplerCount",
        ),
        argument_buffers_support: query_u64_opt(
            dev,
            sel!(argumentBuffersSupport),
            "argumentBuffersSupport",
        ),
        read_write_texture_support: query_u64_opt(
            dev,
            sel!(readWriteTextureSupport),
            "readWriteTextureSupport",
        ),
        sparse_tile_size_in_bytes: query_u64_opt(
            dev,
            sel!(sparseTileSizeInBytes),
            "sparseTileSizeInBytes",
        ),
        maximum_concurrent_compilation_task_count: query_u64_opt(
            dev,
            sel!(maximumConcurrentCompilationTaskCount),
            "maximumConcurrentCompilationTaskCount",
        ),
        largest_vertex_amplification_count: Some(largest_va),
        largest_rasterization_rate_map_layer_count: Some(largest_rm),
        feature_profile: query_u64_opt(dev, sel!(featureProfile), "featureProfile"),
        half_fp_config: query_u64_opt(dev, sel!(halfFPConfig), "halfFPConfig"),
        single_fp_config: query_u64_opt(dev, sel!(singleFPConfig), "singleFPConfig"),
        double_fp_config: query_u64_opt(dev, sel!(doubleFPConfig), "doubleFPConfig"),
    };

    let flags = IdentityFlags {
        is_low_power: query_bool_opt(dev, sel!(isLowPower), "isLowPower"),
        is_headless: query_bool_opt(dev, sel!(isHeadless), "isHeadless"),
        is_removable: query_bool_opt(dev, sel!(isRemovable), "isRemovable"),
        has_unified_memory: query_bool_opt(dev, sel!(hasUnifiedMemory), "hasUnifiedMemory"),
        supports_32bit_float_filtering: query_bool_opt(
            dev,
            sel!(supports32BitFloatFiltering),
            "supports32BitFloatFiltering",
        ),
        supports_32bit_msaa: query_bool_opt(dev, sel!(supports32BitMSAA), "supports32BitMSAA"),
        supports_query_texture_lod: query_bool_opt(
            dev,
            sel!(supportsQueryTextureLOD),
            "supportsQueryTextureLOD",
        ),
        supports_bc_texture_compression: query_bool_opt(
            dev,
            sel!(supportsBCTextureCompression),
            "supportsBCTextureCompression",
        ),
        supports_pull_model_interpolation: query_bool_opt(
            dev,
            sel!(supportsPullModelInterpolation),
            "supportsPullModelInterpolation",
        ),
        are_barycentric_coords_supported: query_bool_opt(
            dev,
            sel!(areBarycentricCoordsSupported),
            "areBarycentricCoordsSupported",
        ),
        supports_shader_barycentric_coordinates: query_bool_opt(
            dev,
            sel!(supportsShaderBarycentricCoordinates),
            "supportsShaderBarycentricCoordinates",
        ),
        supports_dynamic_libraries: query_bool_opt(
            dev,
            sel!(supportsDynamicLibraries),
            "supportsDynamicLibraries",
        ),
        supports_render_dynamic_libraries: query_bool_opt(
            dev,
            sel!(supportsRenderDynamicLibraries),
            "supportsRenderDynamicLibraries",
        ),
        supports_raytracing: query_bool_opt(dev, sel!(supportsRaytracing), "supportsRaytracing"),
        supports_function_pointers: query_bool_opt(
            dev,
            sel!(supportsFunctionPointers),
            "supportsFunctionPointers",
        ),
        supports_function_pointers_from_render: query_bool_opt(
            dev,
            sel!(supportsFunctionPointersFromRender),
            "supportsFunctionPointersFromRender",
        ),
        supports_raytracing_from_render: query_bool_opt(
            dev,
            sel!(supportsRaytracingFromRender),
            "supportsRaytracingFromRender",
        ),
        supports_primitive_motion_blur: query_bool_opt(
            dev,
            sel!(supportsPrimitiveMotionBlur),
            "supportsPrimitiveMotionBlur",
        ),
        supports_placement_sparse: query_bool_opt(
            dev,
            sel!(supportsPlacementSparse),
            "supportsPlacementSparse",
        ),
    };

    IdentityCaps {
        families,
        feature_sets,
        counter_sampling,
        architecture_name,
        formats,
        sizes,
        flags,
    }
}

// ---- Argument buffer layout inspection ----

/// Maps an `MTLDataType` raw enum value to its [`ArgumentKind`] and Tier-2 (size, align).
fn mtl_data_type_info(dt: u64) -> Option<(ArgumentKind, u64, u64)> {
    // Values from Metal/MTLArgument.h (`MTLDataType`).
    match dt {
        // Float..Float4, Float2x2..Float4x4
        3 => Some((ArgumentKind::Constant, 4, 4)),
        4 => Some((ArgumentKind::Constant, 8, 8)),
        5 => Some((ArgumentKind::Constant, 16, 16)),
        6 => Some((ArgumentKind::Constant, 16, 16)),
        7 => Some((ArgumentKind::Constant, 16, 8)),
        8 => Some((ArgumentKind::Constant, 32, 16)),
        9 => Some((ArgumentKind::Constant, 32, 16)),
        10 => Some((ArgumentKind::Constant, 24, 8)),
        11 => Some((ArgumentKind::Constant, 48, 16)),
        12 => Some((ArgumentKind::Constant, 48, 16)),
        13 => Some((ArgumentKind::Constant, 32, 8)),
        14 => Some((ArgumentKind::Constant, 64, 16)),
        15 => Some((ArgumentKind::Constant, 64, 16)),
        // Half..Half4, Half2x2..Half4x4
        16 => Some((ArgumentKind::Constant, 2, 2)),
        17 => Some((ArgumentKind::Constant, 4, 4)),
        18 => Some((ArgumentKind::Constant, 8, 8)),
        19 => Some((ArgumentKind::Constant, 8, 8)),
        20 => Some((ArgumentKind::Constant, 8, 4)),
        21 => Some((ArgumentKind::Constant, 16, 8)),
        22 => Some((ArgumentKind::Constant, 16, 8)),
        23 => Some((ArgumentKind::Constant, 12, 4)),
        24 => Some((ArgumentKind::Constant, 24, 8)),
        25 => Some((ArgumentKind::Constant, 24, 8)),
        26 => Some((ArgumentKind::Constant, 16, 4)),
        27 => Some((ArgumentKind::Constant, 32, 8)),
        28 => Some((ArgumentKind::Constant, 32, 8)),
        // Int..Int4, UInt..UInt4
        29 | 33 => Some((ArgumentKind::Constant, 4, 4)),
        30 | 34 => Some((ArgumentKind::Constant, 8, 8)),
        31 | 35 => Some((ArgumentKind::Constant, 16, 16)),
        32 | 36 => Some((ArgumentKind::Constant, 16, 16)),
        // Short..Short4, UShort..UShort4
        37 | 41 => Some((ArgumentKind::Constant, 2, 2)),
        38 | 42 => Some((ArgumentKind::Constant, 4, 4)),
        39 | 43 => Some((ArgumentKind::Constant, 8, 8)),
        40 | 44 => Some((ArgumentKind::Constant, 8, 8)),
        // Char..Char4, UChar..UChar4, Bool..Bool4
        45 | 49 | 53 => Some((ArgumentKind::Constant, 1, 1)),
        46 | 50 | 54 => Some((ArgumentKind::Constant, 2, 2)),
        47 | 51 | 55 => Some((ArgumentKind::Constant, 4, 4)),
        48 | 52 | 56 => Some((ArgumentKind::Constant, 4, 4)),
        // Resource handles (all 8-byte GPU addresses / MTLResourceIDs on Apple Silicon Tier 2)
        58 => Some((ArgumentKind::Texture, 8, 8)),
        59 => Some((ArgumentKind::Sampler, 8, 8)),
        60 => Some((ArgumentKind::Buffer, 8, 8)),
        // R8/RG8/RGBA8/etc. packed types -> 4 bytes
        62..=76 => Some((ArgumentKind::Constant, 4, 4)),
        78 => Some((ArgumentKind::RenderPipelineState, 8, 8)),
        79 => Some((ArgumentKind::ComputePipelineState, 8, 8)),
        80 => Some((ArgumentKind::IndirectCommandBuffer, 8, 8)),
        // Long..Long4, ULong..ULong4
        81 | 85 => Some((ArgumentKind::Constant, 8, 8)),
        82 | 86 => Some((ArgumentKind::Constant, 16, 16)),
        83 | 87 => Some((ArgumentKind::Constant, 32, 32)),
        84 | 88 => Some((ArgumentKind::Constant, 32, 32)),
        115 => Some((ArgumentKind::VisibleFunctionTable, 8, 8)),
        116 => Some((ArgumentKind::IntersectionFunctionTable, 8, 8)),
        117 | 118 => Some((ArgumentKind::AccelerationStructure, 8, 8)),
        // BFloat..BFloat4
        121 => Some((ArgumentKind::Constant, 2, 2)),
        122 => Some((ArgumentKind::Constant, 4, 4)),
        123 => Some((ArgumentKind::Constant, 8, 8)),
        124 => Some((ArgumentKind::Constant, 8, 8)),
        125 => Some((ArgumentKind::DepthStencilState, 8, 8)),
        _ => None,
    }
}

/// Recursively inspects an `MTLStructType` (from `MTLArgument.bufferStructType`) into an
/// [`ArgumentLayout`].
fn inspect_struct_type(
    st: &AnyObject,
    enc: Option<&AnyObject>,
    encoded_length: u64,
    alignment: u64,
) -> ArgumentLayout {
    let members_arr: Option<Retained<AnyObject>> =
        send_get("members", || unsafe { msg_send![st, members] });
    let mut out = Vec::new();
    if let Some(arr) = members_arr {
        let count: u64 = send_get("count", || unsafe { msg_send![&*arr, count] });
        for i in 0..count {
            let m: Option<Retained<AnyObject>> = send_get("objectAtIndex:", || unsafe {
                msg_send![&*arr, objectAtIndex: i]
            });
            let Some(m) = m else { continue };
            let offset: u64 = send_get("offset", || unsafe { msg_send![&*m, offset] });
            let dt: u64 = send_get("dataType", || unsafe { msg_send![&*m, dataType] });
            let arg_idx: u64 = send_get("argumentIndex", || unsafe {
                msg_send![&*m, argumentIndex]
            });
            let id = arg_idx as u32;

            if dt == 1 {
                // MTLDataTypeStruct
                let sub: Option<Retained<AnyObject>> =
                    send_get("structType", || unsafe { msg_send![&*m, structType] });
                if let Some(sub) = sub {
                    let sub_layout = inspect_struct_type(&sub, None, 0, 1);
                    let span = sub_layout
                        .members
                        .iter()
                        .map(|x| x.count.saturating_mul(x.ids_per_element))
                        .sum::<u32>()
                        .max(1);
                    let size = sub_layout
                        .members
                        .iter()
                        .map(|x| x.offset + x.stride * u64::from(x.count))
                        .max()
                        .unwrap_or(0);
                    out.push(ArgumentMember {
                        id,
                        count: 1,
                        ids_per_element: span,
                        offset,
                        stride: size,
                        size,
                        kind: ArgumentKind::Struct,
                        layout: Some(Box::new(sub_layout)),
                    });
                }
            } else if dt == 2 {
                // MTLDataTypeArray
                let at: Option<Retained<AnyObject>> =
                    send_get("arrayType", || unsafe { msg_send![&*m, arrayType] });
                if let Some(at) = at {
                    let arr_len: u64 = send_get("arrayLength", || unsafe {
                        msg_send![&*at, arrayLength]
                    });
                    let stride: u64 = send_get("stride", || unsafe { msg_send![&*at, stride] });
                    let elem_dt: u64 =
                        send_get("elementType", || unsafe { msg_send![&*at, elementType] });
                    if elem_dt == 1 {
                        let sub: Option<Retained<AnyObject>> = send_get(
                            "elementStructType",
                            || unsafe { msg_send![&*at, elementStructType] },
                        );
                        if let Some(sub) = sub {
                            let sub_layout = inspect_struct_type(&sub, None, stride, 1);
                            let span = sub_layout
                                .members
                                .iter()
                                .map(|x| x.count.saturating_mul(x.ids_per_element))
                                .sum::<u32>()
                                .max(1);
                            out.push(ArgumentMember {
                                id,
                                count: arr_len as u32,
                                ids_per_element: span,
                                offset,
                                stride,
                                size: stride,
                                kind: ArgumentKind::Struct,
                                layout: Some(Box::new(sub_layout)),
                            });
                        }
                    } else if let Some((kind, elem_sz, _)) = mtl_data_type_info(elem_dt) {
                        out.push(ArgumentMember {
                            id,
                            count: arr_len as u32,
                            ids_per_element: 1,
                            offset,
                            stride: stride.max(elem_sz),
                            size: elem_sz,
                            kind,
                            layout: None,
                        });
                    }
                }
            } else if dt == 60 {
                // MTLDataTypePointer (buffer or nested argument buffer)
                let nested = enc.and_then(|parent_enc| {
                    let sub_enc: Option<Retained<AnyObject>> = send_return(
                        "newArgumentEncoderForBufferAtIndex:",
                        || unsafe {
                            msg_send![parent_enc, newArgumentEncoderForBufferAtIndex: arg_idx]
                        },
                    )
                    .ok()
                    .flatten();
                    let sub_enc = sub_enc?;
                    let sub_len: u64 = send_get("encodedLength", || unsafe {
                        msg_send![&*sub_enc, encodedLength]
                    });
                    let sub_align: u64 =
                        send_get("alignment", || unsafe { msg_send![&*sub_enc, alignment] });
                    let pt: Option<Retained<AnyObject>> =
                        send_get("pointerType", || unsafe { msg_send![&*m, pointerType] });
                    let sub_st: Option<Retained<AnyObject>> = pt.and_then(|p| {
                        send_get("elementStructType", || unsafe {
                            msg_send![&*p, elementStructType]
                        })
                    });
                    sub_st.map(|s| {
                        Box::new(inspect_struct_type(&s, Some(&sub_enc), sub_len, sub_align))
                    })
                });
                out.push(ArgumentMember {
                    id,
                    count: 1,
                    ids_per_element: 1,
                    offset,
                    stride: 8,
                    size: 8,
                    kind: ArgumentKind::Buffer,
                    layout: nested,
                });
            } else if let Some((kind, sz, _)) = mtl_data_type_info(dt) {
                out.push(ArgumentMember {
                    id,
                    count: 1,
                    ids_per_element: 1,
                    offset,
                    stride: sz,
                    size: sz,
                    kind,
                    layout: None,
                });
            }
        }
    }
    ArgumentLayout {
        encoded_length,
        alignment,
        members: out,
    }
}

// ---- Descriptor builder helpers ----

fn apply_option_sets_buffer(desc: &AnyObject, options: &[OptionSet]) {
    for &opt in options {
        match opt {
            OptionSet::ResourceOptions(v) => {
                send_get("setResourceOptions:", || unsafe {
                    let _: () = msg_send![desc, setResourceOptions: v];
                });
            }
            OptionSet::ResourceOptionsOr(bits) => {
                let cur: u64 = send_get("resourceOptions", || unsafe {
                    msg_send![desc, resourceOptions]
                });
                send_get("setResourceOptions:", || unsafe {
                    let _: () = msg_send![desc, setResourceOptions: cur | bits];
                });
            }
            OptionSet::StorageMode(sm) => {
                send_get("setStorageMode:", || unsafe {
                    let _: () = msg_send![desc, setStorageMode: sm];
                });
            }
            OptionSet::HazardTrackingMode(_) => {
                // Spec: not sent on a buffer descriptor.
            }
        }
    }
}

fn apply_option_sets_heap(desc: &AnyObject, options: &[OptionSet]) {
    for &opt in options {
        match opt {
            OptionSet::ResourceOptions(v) => {
                send_get("setResourceOptions:", || unsafe {
                    let _: () = msg_send![desc, setResourceOptions: v];
                });
            }
            OptionSet::ResourceOptionsOr(bits) => {
                let cur: u64 = send_get("resourceOptions", || unsafe {
                    msg_send![desc, resourceOptions]
                });
                send_get("setResourceOptions:", || unsafe {
                    let _: () = msg_send![desc, setResourceOptions: cur | bits];
                });
            }
            OptionSet::StorageMode(sm) => {
                send_get("setStorageMode:", || unsafe {
                    let _: () = msg_send![desc, setStorageMode: sm];
                });
            }
            OptionSet::HazardTrackingMode(hm) => {
                send_get("setHazardTrackingMode:", || unsafe {
                    let _: () = msg_send![desc, setHazardTrackingMode: hm];
                });
            }
        }
    }
}

fn build_linked_functions(linked: &LinkedFunctionsDesc<MetalPlatform>) -> Option<Retained<AnyObject>> {
    if linked.is_empty() {
        return None;
    }
    let cls = get_class(c"MTLLinkedFunctions")
        .unwrap_or_else(|| unreachable_class("MTLLinkedFunctions"));
    let lf: Retained<AnyObject> = send_get("linkedFunctions", || unsafe {
        msg_send![cls, linkedFunctions]
    });
    if !linked.functions.is_empty() {
        let ptrs: Vec<*const AnyObject> = linked
            .functions
            .iter()
            .map(|f| f.as_ptr().cast_const())
            .collect();
        let arr = unsafe { ns_array_from_ptrs(&ptrs) };
        send_get("setFunctions:", || unsafe {
            let _: () = msg_send![&*lf, setFunctions: &*arr];
        });
    }
    if !linked.binary_functions.is_empty() {
        let ptrs: Vec<*const AnyObject> = linked
            .binary_functions
            .iter()
            .map(|f| f.as_ptr().cast_const())
            .collect();
        let arr = unsafe { ns_array_from_ptrs(&ptrs) };
        send_get("setBinaryFunctions:", || unsafe {
            let _: () = msg_send![&*lf, setBinaryFunctions: &*arr];
        });
    }
    if !linked.groups.is_empty() {
        let dict_cls = get_class(c"NSMutableDictionary")
            .unwrap_or_else(|| unreachable_class("NSMutableDictionary"));
        let dict: Retained<AnyObject> =
            send_get("dictionary", || unsafe { msg_send![dict_cls, dictionary] });
        for (name, funcs) in &linked.groups {
            let k = ns_string(name);
            let ptrs: Vec<*const AnyObject> =
                funcs.iter().map(|f| f.as_ptr().cast_const()).collect();
            let arr = unsafe { ns_array_from_ptrs(&ptrs) };
            send_get("setObject:forKey:", || unsafe {
                let _: () = msg_send![&*dict, setObject: &*arr, forKey: &*k];
            });
        }
        send_get("setGroups:", || unsafe {
            let _: () = msg_send![&*lf, setGroups: &*dict];
        });
    }
    if !linked.private_functions.is_empty() {
        let ptrs: Vec<*const AnyObject> = linked
            .private_functions
            .iter()
            .map(|f| f.as_ptr().cast_const())
            .collect();
        let arr = unsafe { ns_array_from_ptrs(&ptrs) };
        send_get("setPrivateFunctions:", || unsafe {
            let _: () = msg_send![&*lf, setPrivateFunctions: &*arr];
        });
    }
    Some(lf)
}

fn build_vertex_descriptor(vd: &VertexDesc) -> Retained<AnyObject> {
    let cls = get_class(c"MTLVertexDescriptor")
        .unwrap_or_else(|| unreachable_class("MTLVertexDescriptor"));
    let obj: Retained<AnyObject> = send_get("vertexDescriptor", || unsafe {
        msg_send![cls, vertexDescriptor]
    });
    let layouts: Retained<AnyObject> =
        send_get("layouts", || unsafe { msg_send![&*obj, layouts] });
    for l in &vd.layouts {
        let item: Retained<AnyObject> = send_get("objectAtIndexedSubscript:", || unsafe {
            msg_send![&*layouts, objectAtIndexedSubscript: l.buffer_index]
        });
        send_get("setStride:", || unsafe {
            let _: () = msg_send![&*item, setStride: l.stride];
            let _: () = msg_send![&*item, setStepFunction: l.step_function];
            let _: () = msg_send![&*item, setStepRate: l.step_rate];
        });
    }
    let attrs: Retained<AnyObject> =
        send_get("attributes", || unsafe { msg_send![&*obj, attributes] });
    for a in &vd.attributes {
        let item: Retained<AnyObject> = send_get("objectAtIndexedSubscript:", || unsafe {
            msg_send![&*attrs, objectAtIndexedSubscript: a.attribute_index]
        });
        send_get("setFormat:", || unsafe {
            let _: () = msg_send![&*item, setFormat: a.format];
            let _: () = msg_send![&*item, setOffset: a.offset];
            let _: () = msg_send![&*item, setBufferIndex: a.buffer_index];
        });
    }
    obj
}

fn build_stage_input_descriptor(si: &StageInputDesc) -> Retained<AnyObject> {
    let cls = get_class(c"MTLStageInputOutputDescriptor")
        .unwrap_or_else(|| unreachable_class("MTLStageInputOutputDescriptor"));
    let obj: Retained<AnyObject> = send_get("stageInputOutputDescriptor", || unsafe {
        msg_send![cls, stageInputOutputDescriptor]
    });
    let layouts: Retained<AnyObject> =
        send_get("layouts", || unsafe { msg_send![&*obj, layouts] });
    for l in &si.layouts {
        let item: Retained<AnyObject> = send_get("objectAtIndexedSubscript:", || unsafe {
            msg_send![&*layouts, objectAtIndexedSubscript: l.buffer_index]
        });
        send_get("setStride:", || unsafe {
            let _: () = msg_send![&*item, setStride: l.stride];
            let _: () = msg_send![&*item, setStepFunction: l.step_function];
            let _: () = msg_send![&*item, setStepRate: l.step_rate];
        });
    }
    let attrs: Retained<AnyObject> =
        send_get("attributes", || unsafe { msg_send![&*obj, attributes] });
    for a in &si.attributes {
        let item: Retained<AnyObject> = send_get("objectAtIndexedSubscript:", || unsafe {
            msg_send![&*attrs, objectAtIndexedSubscript: a.attribute_index]
        });
        send_get("setFormat:", || unsafe {
            let _: () = msg_send![&*item, setFormat: a.format];
            let _: () = msg_send![&*item, setOffset: a.offset];
            let _: () = msg_send![&*item, setBufferIndex: a.buffer_index];
        });
    }
    send_get("setIndexType:", || unsafe {
        let _: () = msg_send![&*obj, setIndexType: si.index_type];
        let _: () = msg_send![&*obj, setIndexBufferIndex: si.index_buffer_index];
    });
    obj
}

fn apply_color_attachments(colors_arr: &AnyObject, colors: &[(u64, ColorAttachmentDesc)]) {
    for &(idx, ref ca) in colors {
        let item: Retained<AnyObject> = send_get("objectAtIndexedSubscript:", || unsafe {
            msg_send![colors_arr, objectAtIndexedSubscript: idx]
        });
        send_get("colorAttachment", || unsafe {
            let _: () = msg_send![&*item, setPixelFormat: ca.pixel_format];
            let _: () = msg_send![&*item, setBlendingEnabled: Bool::new(ca.blending_enabled)];
            let _: () = msg_send![&*item, setSourceRGBBlendFactor: ca.source_rgb_blend_factor];
            let _: () =
                msg_send![&*item, setDestinationRGBBlendFactor: ca.destination_rgb_blend_factor];
            let _: () = msg_send![&*item, setRgbBlendOperation: ca.rgb_blend_operation];
            let _: () =
                msg_send![&*item, setSourceAlphaBlendFactor: ca.source_alpha_blend_factor];
            let _: () = msg_send![
                &*item,
                setDestinationAlphaBlendFactor: ca.destination_alpha_blend_factor
            ];
            let _: () = msg_send![&*item, setAlphaBlendOperation: ca.alpha_blend_operation];
            let _: () = msg_send![&*item, setWriteMask: ca.write_mask];
        });
    }
}

fn apply_stencil_desc(face: &AnyObject, s: &StencilDesc) {
    send_get("stencilFace", || unsafe {
        let _: () = msg_send![face, setStencilCompareFunction: s.stencil_compare_function];
        let _: () = msg_send![face, setStencilFailureOperation: s.stencil_failure_operation];
        let _: () = msg_send![face, setDepthFailureOperation: s.depth_failure_operation];
        let _: () = msg_send![face, setDepthStencilPassOperation: s.depth_stencil_pass_operation];
        let _: () = msg_send![face, setReadMask: s.read_mask];
        let _: () = msg_send![face, setWriteMask: s.write_mask];
    });
}

// ---- `GpuDevice<MetalPlatform>` implementation ----

impl GpuDevice<MetalPlatform> for MetalDevice {
    fn allow_foreign_libraries(&self) {
        if responds(self.as_obj(), sel!(allowLibrariesFromOtherPlatforms)) {
            send_get("allowLibrariesFromOtherPlatforms", || unsafe {
                let _: () = msg_send![self.as_obj(), allowLibrariesFromOtherPlatforms];
            });
        }
    }

    fn argument_layout(&self, arguments: &[ArgumentDesc]) -> RaiseResult<Option<ArgumentLayout>> {
        if arguments.is_empty() {
            return Ok(None);
        }
        let desc_cls = get_class(c"MTLArgumentDescriptor")
            .unwrap_or_else(|| unreachable_class("MTLArgumentDescriptor"));
        autoreleasepool(|_| {
            let mut descriptors: Vec<Retained<AnyObject>> = Vec::with_capacity(arguments.len());
            for a in arguments {
                let d: Retained<AnyObject> = send_return("argumentDescriptor", || unsafe {
                    msg_send![desc_cls, argumentDescriptor]
                })?;
                send_return("setDataType:", || unsafe {
                    let _: () = msg_send![&*d, setDataType: a.data_type];
                    let _: () = msg_send![&*d, setIndex: a.index];
                    let _: () = msg_send![&*d, setArrayLength: a.array_length];
                    let _: () = msg_send![&*d, setAccess: a.access];
                    let _: () = msg_send![&*d, setTextureType: a.texture_type];
                    let _: () =
                        msg_send![&*d, setConstantBlockAlignment: a.constant_block_alignment];
                })?;
                descriptors.push(d);
            }
            let ptrs: Vec<*const AnyObject> = descriptors
                .iter()
                .map(|d| Retained::as_ptr(d))
                .collect();
            let arr = unsafe { ns_array_from_ptrs(&ptrs) };
            let enc: Option<Retained<AnyObject>> =
                send_return("newArgumentEncoderWithArguments:", || unsafe {
                    msg_send![self.as_obj(), newArgumentEncoderWithArguments: &*arr]
                })?;
            let Some(enc) = enc else {
                return Ok(None);
            };
            let encoded_length: u64 = send_get("encodedLength", || unsafe {
                msg_send![&*enc, encodedLength]
            });
            let alignment: u64 =
                send_get("alignment", || unsafe { msg_send![&*enc, alignment] });

            // Compute Apple Silicon Tier 2 member offsets in index order, verifying against
            // `_MTLIndirectArgumentBufferLayout.constantOffsetAtIndex:` when available.
            let layout_obj: Option<Retained<AnyObject>> = if responds(&enc, sel!(layout)) {
                send_get("layout", || unsafe { msg_send![&*enc, layout] })
            } else {
                None
            };
            let has_const_off = layout_obj
                .as_ref()
                .is_some_and(|l| responds(l, sel!(constantOffsetAtIndex:)));

            let mut sorted: Vec<&ArgumentDesc> = arguments.iter().collect();
            sorted.sort_by_key(|a| a.index);

            let mut members = Vec::with_capacity(sorted.len());
            let mut cursor: u64 = 0;
            for a in sorted {
                let Some((kind, elem_sz, elem_align)) = mtl_data_type_info(a.data_type) else {
                    return Ok(None);
                };
                let align = elem_align.max(a.constant_block_alignment).max(1);
                let count = if a.array_length == 0 {
                    1
                } else {
                    a.array_length
                };
                let stride = (elem_sz + align - 1) & !(align - 1);
                let mut offset = (cursor + align - 1) & !(align - 1);
                if kind == ArgumentKind::Constant
                    && has_const_off
                    && let Some(ref lo) = layout_obj
                {
                    let queried: u64 = send_get("constantOffsetAtIndex:", || unsafe {
                        msg_send![&**lo, constantOffsetAtIndex: a.index]
                    });
                    if queried != u64::MAX && queried < encoded_length {
                        offset = queried;
                    }
                }
                cursor = offset.saturating_add(stride.saturating_mul(count));
                members.push(ArgumentMember {
                    id: a.index as u32,
                    count: count as u32,
                    ids_per_element: 1,
                    offset,
                    stride,
                    size: elem_sz,
                    kind,
                    layout: None,
                });
            }

            Ok(Some(ArgumentLayout {
                encoded_length,
                alignment,
                members,
            }))
        })
    }

    fn function_argument_layout(
        &self,
        function: &MetalFunction,
        buffer_index: u64,
    ) -> RaiseResult<Option<ArgumentLayout>> {
        autoreleasepool(|_| {
            let mut refl: *mut AnyObject = std::ptr::null_mut();
            let enc: Option<Retained<AnyObject>> =
                send_return("newArgumentEncoderWithBufferIndex:reflection:", || unsafe {
                    msg_send![
                        function.as_obj(),
                        newArgumentEncoderWithBufferIndex: buffer_index,
                        reflection: &mut refl
                    ]
                })?;
            let Some(enc) = enc else {
                return Ok(None);
            };
            let encoded_length: u64 = send_get("encodedLength", || unsafe {
                msg_send![&*enc, encodedLength]
            });
            let alignment: u64 =
                send_get("alignment", || unsafe { msg_send![&*enc, alignment] });
            if refl.is_null() {
                return Ok(Some(ArgumentLayout {
                    encoded_length,
                    alignment,
                    members: Vec::new(),
                }));
            }
            let st: Option<Retained<AnyObject>> = send_get("bufferStructType", || unsafe {
                msg_send![refl, bufferStructType]
            });
            let Some(st) = st else {
                return Ok(Some(ArgumentLayout {
                    encoded_length,
                    alignment,
                    members: Vec::new(),
                }));
            };
            Ok(Some(inspect_struct_type(
                &st,
                Some(&enc),
                encoded_length,
                alignment,
            )))
        })
    }

    fn heap_texture_size_and_align(
        &self,
        desc: &MetalTextureDescriptor,
    ) -> RaiseResult<SizeAndAlign> {
        let sa: MTLSizeAndAlign =
            send_return("heapTextureSizeAndAlignWithDescriptor:", || unsafe {
                msg_send![
                    self.as_obj(),
                    heapTextureSizeAndAlignWithDescriptor: desc.as_obj()
                ]
            })?;
        Ok(from_size_and_align(sa))
    }

    fn new_buffer_over_host_memory(
        &self,
        on: OnFault,
        bytes: HostRange<'_>,
        options: u64,
        deallocator: Option<NoCopyDeallocator>,
    ) -> RaiseResult<Option<MetalBuffer>> {
        let block = deallocator.map(|dealloc| {
            let cell = Mutex::new(Some(dealloc));
            RcBlock::new(move |_ptr: *mut c_void, _len: usize| {
                let _ours = enter_ours();
                if let Some(f) = cell.lock().take() {
                    f();
                }
            })
        });
        let ptr: *mut c_void = bytes.ptr().as_ptr::<c_void>();
        let len = bytes.len();
        let buf: Option<Retained<AnyObject>> = send_raise(
            "newBufferWithBytesNoCopy:length:options:deallocator:",
            on,
            || unsafe {
                match &block {
                    Some(b) => msg_send![
                        self.as_obj(),
                        newBufferWithBytesNoCopy: ptr,
                        length: len,
                        options: options,
                        deallocator: &**b
                    ],
                    None => msg_send![
                        self.as_obj(),
                        newBufferWithBytesNoCopy: ptr,
                        length: len,
                        options: options,
                        deallocator: std::ptr::null::<c_void>()
                    ],
                }
            },
        )?;
        Ok(buf.map(|o| MetalBuffer::new(o, self.clone_ref())))
    }

    fn new_buffer_of_length(
        &self,
        on: OnFault,
        length: u64,
        options: u64,
    ) -> RaiseResult<Option<MetalBuffer>> {
        let buf: Option<Retained<AnyObject>> =
            send_raise("newBufferWithLength:options:", on, || unsafe {
                msg_send![
                    self.as_obj(),
                    newBufferWithLength: length,
                    options: options
                ]
            })?;
        Ok(buf.map(|o| MetalBuffer::new(o, self.clone_ref())))
    }

    fn new_command_queue(&self) -> Option<MetalCommandQueue> {
        let q: Option<Retained<AnyObject>> = send_get("newCommandQueue", || unsafe {
            msg_send![self.as_obj(), newCommandQueue]
        });
        q.map(|o| MetalCommandQueue::new(o, self.clone_ref()))
    }

    fn new_command_queue_unshared(&self) -> Option<MetalCommandQueue> {
        self.new_command_queue()
    }

    fn settle(
        &self,
        bounds: SettleBounds,
        waiting: &mut dyn FnMut(usize),
    ) -> Result<Settled, String> {
        self.inner.tracker.settle(bounds, waiting)
    }

    fn copies_guest_ram(&self) -> bool {
        false
    }

    fn is_integrated(&self) -> bool {
        true
    }

    fn new_compute_pipeline_state_for_function(
        &self,
        compute_function: Option<&MetalFunction>,
    ) -> Result<Option<MetalComputePipeline>, NsErrorText> {
        autoreleasepool(|_| {
            let f = compute_function.map_or(std::ptr::null_mut(), |x| x.as_ptr());
            let mut err: *mut AnyObject = std::ptr::null_mut();
            let ps: Option<Retained<AnyObject>> =
                send_get("newComputePipelineStateWithFunction:error:", || unsafe {
                    msg_send![
                        self.as_obj(),
                        newComputePipelineStateWithFunction: f,
                        error: &mut err
                    ]
                });
            match ps {
                Some(o) => Ok(Some(MetalComputePipeline::from_retained(o))),
                None => {
                    if err.is_null() {
                        Ok(None)
                    } else {
                        Err(unsafe { ns_error_to_text(err) })
                    }
                }
            }
        })
    }

    fn new_shader_library(&self) -> Result<Option<MetalLibrary>, NsErrorText> {
        let res = self
            .inner
            .shaders
            .get_or_init(|| shaders::compile_shader_library(self.as_obj()));
        match res {
            Ok(Some(lib)) => Ok(Some(lib.clone_ref())),
            Ok(None) => Ok(None),
            Err(e) => Err(e.clone()),
        }
    }

    fn new_event(&self, on: OnFault) -> RaiseResult<Option<MetalEvent>> {
        let e: Option<Retained<AnyObject>> =
            send_raise("newEvent", on, || unsafe { msg_send![self.as_obj(), newEvent] })?;
        Ok(e.map(MetalEvent::from_retained))
    }

    fn new_fence(&self) -> RaiseResult<Option<MetalFence>> {
        let f: Option<Retained<AnyObject>> =
            send_return("newFence", || unsafe { msg_send![self.as_obj(), newFence] })?;
        Ok(f.map(MetalFence::from_retained))
    }

    fn new_library(&self, data: &[u8]) -> RaiseResult<Result<Option<MetalLibrary>, NsErrorText>> {
        autoreleasepool(|_| {
            let Some(dd) = dispatch_data_from_bytes(data) else {
                return Ok(Ok(None));
            };
            let mut err: *mut AnyObject = std::ptr::null_mut();
            let lib: Option<Retained<AnyObject>> =
                send_return("newLibraryWithData:error:", || unsafe {
                    msg_send![
                        self.as_obj(),
                        newLibraryWithData: dd.as_obj(),
                        error: &mut err
                    ]
                })?;
            match lib {
                Some(l) => Ok(Ok(Some(MetalLibrary::from_retained(l)))),
                None => {
                    if err.is_null() {
                        Ok(Ok(None))
                    } else {
                        Ok(Err(unsafe { ns_error_to_text(err) }))
                    }
                }
            }
        })
    }

    fn new_dynamic_library(
        &self,
        library: &MetalLibrary,
    ) -> RaiseResult<Result<Option<MetalDynamicLibrary>, NsErrorText>> {
        autoreleasepool(|_| {
            let mut err: *mut AnyObject = std::ptr::null_mut();
            let dl: Option<Retained<AnyObject>> =
                send_return("newDynamicLibrary:error:", || unsafe {
                    msg_send![
                        self.as_obj(),
                        newDynamicLibrary: library.as_obj(),
                        error: &mut err
                    ]
                })?;
            match dl {
                Some(o) => Ok(Ok(Some(MetalDynamicLibrary::from_retained(o)))),
                None => {
                    if err.is_null() {
                        Ok(Ok(None))
                    } else {
                        Ok(Err(unsafe { ns_error_to_text(err) }))
                    }
                }
            }
        })
    }

    fn new_rate_map(&self, descriptor: &MetalRateMapDescriptor) -> RaiseResult<Option<MetalRateMap>> {
        let rm: Option<Retained<AnyObject>> =
            send_return("newRasterizationRateMapWithDescriptor:", || unsafe {
                msg_send![
                    self.as_obj(),
                    newRasterizationRateMapWithDescriptor: descriptor.as_obj()
                ]
            })?;
        Ok(rm.map(MetalRateMap::from_retained))
    }

    fn new_shared_event(&self) -> Option<MetalSharedEvent> {
        let e: Option<Retained<AnyObject>> = send_get("newSharedEvent", || unsafe {
            msg_send![self.as_obj(), newSharedEvent]
        });
        e.map(MetalSharedEvent::from_retained)
    }

    fn new_shared_texture(
        &self,
        descriptor: &MetalTextureDescriptor,
    ) -> RaiseResult<Option<MetalTexture>> {
        let t: Option<Retained<AnyObject>> =
            send_return("newSharedTextureWithDescriptor:", || unsafe {
                msg_send![self.as_obj(), newSharedTextureWithDescriptor: descriptor.as_obj()]
            })?;
        Ok(t.map(|o| MetalTexture::new(o, self.clone_ref())))
    }

    fn open_shared_texture(
        &self,
        handle: Option<&MetalSharedTextureHandle>,
        resource_index: u64,
    ) -> RaiseResult<Option<MetalTexture>> {
        let h = handle.map_or(std::ptr::null_mut(), |x| x.as_ptr());
        let t: Option<Retained<AnyObject>> = if resource_index != 0
            && responds(
                self.as_obj(),
                sel!(newSharedTextureWithHandle:withResourceIndex:),
            ) {
            send_return("newSharedTextureWithHandle:withResourceIndex:", || unsafe {
                msg_send![
                    self.as_obj(),
                    newSharedTextureWithHandle: h,
                    withResourceIndex: resource_index
                ]
            })?
        } else {
            send_return("newSharedTextureWithHandle:", || unsafe {
                msg_send![self.as_obj(), newSharedTextureWithHandle: h]
            })?
        };
        Ok(t.map(|o| MetalTexture::new(o, self.clone_ref())))
    }

    fn new_texture(
        &self,
        on: OnFault,
        descriptor: &MetalTextureDescriptor,
    ) -> RaiseResult<Option<MetalTexture>> {
        let t: Option<Retained<AnyObject>> =
            send_raise("newTextureWithDescriptor:", on, || unsafe {
                msg_send![self.as_obj(), newTextureWithDescriptor: descriptor.as_obj()]
            })?;
        Ok(t.map(|o| MetalTexture::new(o, self.clone_ref())))
    }

    fn reserve_resource_indices(&self, resource_type: u64, indices: &[u64]) -> RaiseResult<()> {
        if !responds(
            self.as_obj(),
            sel!(reserveResourceIndicesForResourceType:indices:indexCount:),
        ) {
            return Ok(());
        }
        send_return("reserveResourceIndicesForResourceType:indices:indexCount:", || unsafe {
            let _: () = msg_send![
                self.as_obj(),
                reserveResourceIndicesForResourceType: resource_type,
                indices: indices.as_ptr(),
                indexCount: indices.len() as u64
            ];
        })
    }

    fn pixel_format_info(&self, format: u64) -> PixelFormatInfo {
        let raw = send_get("MTLPixelFormatGetInfoForDevice()", || unsafe {
            MTLPixelFormatGetInfoForDevice(self.as_ptr(), format)
        });
        let name = if raw.name.is_null() {
            None
        } else {
            // SAFETY: Metal's static pixel format name table string.
            Some(
                unsafe { CStr::from_ptr(raw.name) }
                    .to_string_lossy()
                    .into_owned(),
            )
        };
        PixelFormatInfo {
            name,
            flags: raw.flags,
            cast_class: raw.cast_class,
            block_bytes: raw.block_bytes,
            block_width: raw.block_width,
            block_height: raw.block_height,
            block_depth: raw.block_depth,
        }
    }

    fn texture_level_info(&self, q: &TextureLevelQuery) -> TextureLevelInfo {
        send_get("MTLGetTextureLevelInfoForDeviceWithOptions()", || unsafe {
            MTLGetTextureLevelInfoForDeviceWithOptions(
                self.as_ptr(),
                q.pixel_format,
                q.width,
                q.height,
                q.depth,
                q.array_length,
                q.options,
                q.flags,
            )
        })
    }

    fn caps(&self) -> Arc<DeviceCaps> {
        Arc::clone(
            self.inner
                .caps
                .get_or_init(|| Arc::new(read_device_caps(self.as_obj()))),
        )
    }

    fn identity_caps(&self) -> IdentityCaps {
        read_identity_caps(self.as_obj())
    }

    fn takes_private_render_state(&self) -> bool {
        true
    }

    fn own_memory_budget(&self) -> u64 {
        send_get("recommendedMaxWorkingSetSize", || unsafe {
            msg_send![self.as_obj(), recommendedMaxWorkingSetSize]
        })
    }

    fn memory_heaps_total(&self) -> u64 {
        self.own_memory_budget()
    }

    fn makes_opencl_mode_pipelines(&self) -> bool {
        true
    }

    fn new_buffer(&self, desc: BufferDesc<'_>) -> RaiseResult<Option<MetalBuffer>> {
        let cls = get_class(c"MTLBufferDescriptor")
            .unwrap_or_else(|| unreachable_class("MTLBufferDescriptor"));
        let bd: Retained<AnyObject> = send_get("new", || unsafe { msg_send![cls, new] });
        send_get("setLength:", || unsafe {
            let _: () = msg_send![&*bd, setLength: desc.length];
        });
        apply_option_sets_buffer(&bd, &desc.options);
        if let Some(addr) = desc.pinned_gpu_address
            && responds(&bd, sel!(setPinnedGPUAddress:))
        {
            send_get("setPinnedGPUAddress:", || unsafe {
                let _: () = msg_send![&*bd, setPinnedGPUAddress: addr];
            });
        }
        if let Some(contents) = desc.contents {
            send_get("setContents:", || unsafe {
                let _: () = msg_send![&*bd, setContents: contents.ptr().as_ptr::<c_void>()];
            });
        }
        if desc.no_copy {
            send_get("setNoCopy:", || unsafe {
                let _: () = msg_send![&*bd, setNoCopy: Bool::new(true)];
            });
        }
        let _block_keepalive = desc.deallocator.map(|dealloc| {
            let cell = Mutex::new(Some(dealloc));
            let block = RcBlock::new(move |ptr: *mut c_void, len: usize| {
                let _ours = enter_ours();
                if let Some(f) = cell.lock().take() {
                    f(HostPtr::from_ptr(ptr), len as u64);
                }
            });
            send_get("setDeallocator:", || unsafe {
                let _: () = msg_send![&*bd, setDeallocator: &*block];
            });
            block
        });
        let mut buf: Option<Retained<AnyObject>> =
            send_return("newBufferWithDescriptor:", || unsafe {
                msg_send![self.as_obj(), newBufferWithDescriptor: &*bd]
            })?;
        if buf.is_none()
            && desc.pinned_gpu_address.is_some()
            && responds(&bd, sel!(setPinnedGPUAddress:))
        {
            send_get("setPinnedGPUAddress:", || unsafe {
                let _: () = msg_send![&*bd, setPinnedGPUAddress: 0u64];
            });
            buf = send_return("newBufferWithDescriptor:", || unsafe {
                msg_send![self.as_obj(), newBufferWithDescriptor: &*bd]
            })?;
        }
        Ok(buf.map(|o| MetalBuffer::new(o, self.clone_ref())))
    }

    fn new_heap(&self, desc: &HeapDesc) -> RaiseResult<HeapMade<MetalPlatform>> {
        let cls = get_class(c"MTLHeapDescriptor")
            .unwrap_or_else(|| unreachable_class("MTLHeapDescriptor"));
        let hd: Retained<AnyObject> = send_get("new", || unsafe { msg_send![cls, new] });
        send_get("setSize:", || unsafe {
            let _: () = msg_send![&*hd, setSize: desc.size];
            let _: () = msg_send![&*hd, setType: desc.heap_type];
        });
        apply_option_sets_heap(&hd, &desc.options);
        if let Some(addr) = desc.pinned_gpu_address
            && responds(&hd, sel!(setPinnedGPUAddress:))
        {
            send_get("setPinnedGPUAddress:", || unsafe {
                let _: () = msg_send![&*hd, setPinnedGPUAddress: addr];
            });
        }
        let mut heap: Option<Retained<AnyObject>> =
            send_return("newHeapWithDescriptor:", || unsafe {
                msg_send![self.as_obj(), newHeapWithDescriptor: &*hd]
            })?;
        if heap.is_none()
            && desc.pinned_gpu_address.is_some()
            && responds(&hd, sel!(setPinnedGPUAddress:))
        {
            send_get("setPinnedGPUAddress:", || unsafe {
                let _: () = msg_send![&*hd, setPinnedGPUAddress: 0u64];
            });
            heap = send_return("newHeapWithDescriptor:", || unsafe {
                msg_send![self.as_obj(), newHeapWithDescriptor: &*hd]
            })?;
        }
        let descriptor_resource_options: u64 = send_get("resourceOptions", || unsafe {
            msg_send![&*hd, resourceOptions]
        });
        Ok(HeapMade {
            heap: heap.map(|o| MetalHeap::new(o, self.clone_ref(), None)),
            descriptor_resource_options,
        })
    }

    fn new_heap_over_host_memory(
        &self,
        bytes: HostRange<'_>,
        desc: &HeapDesc,
        deallocator: Option<NoCopyDeallocator>,
    ) -> RaiseResult<HeapMade<MetalPlatform>> {
        #[repr(C)]
        struct MtlAddressRange {
            address: u64,
            length: u64,
        }
        // SAFETY: Matches Apple's `MTLAddressRange` (`{MTLAddressRange=QQ}`).
        unsafe impl objc2::encode::Encode for MtlAddressRange {
            const ENCODING: objc2::encode::Encoding = objc2::encode::Encoding::Struct(
                "MTLAddressRange",
                &[
                    objc2::encode::Encoding::ULongLong,
                    objc2::encode::Encoding::ULongLong,
                ],
            );
        }
        // SAFETY: Pointer encoding for `const MTLAddressRange *` (`^{MTLAddressRange=QQ}`).
        unsafe impl objc2::encode::RefEncode for MtlAddressRange {
            const ENCODING_REF: objc2::encode::Encoding =
                objc2::encode::Encoding::Pointer(&<Self as objc2::encode::Encode>::ENCODING);
        }

        let cls = get_class(c"MTLHeapDescriptor")
            .unwrap_or_else(|| unreachable_class("MTLHeapDescriptor"));
        let hd: Retained<AnyObject> = send_get("new", || unsafe { msg_send![cls, new] });
        send_get("setSize:", || unsafe {
            let _: () = msg_send![&*hd, setSize: desc.size];
            let _: () = msg_send![&*hd, setType: desc.heap_type];
        });
        apply_option_sets_heap(&hd, &desc.options);

        let descriptor_resource_options: u64 = send_get("resourceOptions", || unsafe {
            msg_send![&*hd, resourceOptions]
        });

        let Some(arr_cls) = get_class(c"MTLResourceAddressRangeArray") else {
            return Ok(HeapMade {
                heap: None,
                descriptor_resource_options,
            });
        };
        if !responds(&hd, sel!(setAddressRanges:)) {
            return Ok(HeapMade {
                heap: None,
                descriptor_resource_options,
            });
        }

        let range = MtlAddressRange {
            address: bytes.ptr().addr() as u64,
            length: bytes.len(),
        };
        let ranges_obj: Option<Retained<AnyObject>> =
            send_return("initWithRanges:count:", || unsafe {
                let alloc: *mut AnyObject = msg_send![arr_cls, alloc];
                let raw: *mut AnyObject =
                    msg_send![alloc, initWithRanges: &range as *const MtlAddressRange, count: 1u64];
                std::ptr::NonNull::new(raw).and_then(|nn| Retained::from_raw(nn.as_ptr()))
            })?;
        let Some(ranges_obj) = ranges_obj else {
            return Ok(HeapMade {
                heap: None,
                descriptor_resource_options,
            });
        };
        send_get("setAddressRanges:", || unsafe {
            let _: () = msg_send![&*hd, setAddressRanges: &*ranges_obj];
        });

        // Do not force an unreserved guest GPU VA pin on Apple AGX; if pinned_gpu_address is set
        // try with it first, and retry unpinned if Metal rejects the foreign address range.
        if let Some(addr) = desc.pinned_gpu_address
            && responds(&hd, sel!(setPinnedGPUAddress:))
        {
            send_get("setPinnedGPUAddress:", || unsafe {
                let _: () = msg_send![&*hd, setPinnedGPUAddress: addr];
            });
        }
        let mut heap: Option<Retained<AnyObject>> =
            send_return("newHeapWithDescriptor:", || unsafe {
                msg_send![self.as_obj(), newHeapWithDescriptor: &*hd]
            })?;
        if heap.is_none()
            && desc.pinned_gpu_address.is_some()
            && responds(&hd, sel!(setPinnedGPUAddress:))
        {
            send_get("setPinnedGPUAddress:", || unsafe {
                let _: () = msg_send![&*hd, setPinnedGPUAddress: 0u64];
            });
            heap = send_return("newHeapWithDescriptor:", || unsafe {
                msg_send![self.as_obj(), newHeapWithDescriptor: &*hd]
            })?;
        }

        let made = heap.map(|o| {
            let guard = deallocator.map(HeapDeallocGuard::new);
            MetalHeap::new(o, self.clone_ref(), guard)
        });
        Ok(HeapMade {
            heap: made,
            descriptor_resource_options,
        })
    }

    fn new_sampler_state(&self, desc: &SamplerDesc) -> RaiseResult<Option<MetalSamplerState>> {
        let cls = get_class(c"MTLSamplerDescriptor")
            .unwrap_or_else(|| unreachable_class("MTLSamplerDescriptor"));
        let sd: Retained<AnyObject> = send_get("new", || unsafe { msg_send![cls, new] });
        let o = &*sd;
        if let Some(v) = desc.min_filter {
            send_get("setMinFilter:", || unsafe {
                let _: () = msg_send![o, setMinFilter: v];
            });
        }
        if let Some(v) = desc.mag_filter {
            send_get("setMagFilter:", || unsafe {
                let _: () = msg_send![o, setMagFilter: v];
            });
        }
        if let Some(v) = desc.lod_average {
            send_get("setLodAverage:", || unsafe {
                let _: () = msg_send![o, setLodAverage: Bool::new(v)];
            });
        }
        if let Some(v) = desc.compare_function {
            send_get("setCompareFunction:", || unsafe {
                let _: () = msg_send![o, setCompareFunction: v];
            });
        }
        if let Some(v) = desc.s_address_mode {
            send_get("setSAddressMode:", || unsafe {
                let _: () = msg_send![o, setSAddressMode: v];
            });
        }
        if let Some(v) = desc.t_address_mode {
            send_get("setTAddressMode:", || unsafe {
                let _: () = msg_send![o, setTAddressMode: v];
            });
        }
        if let Some(v) = desc.r_address_mode {
            send_get("setRAddressMode:", || unsafe {
                let _: () = msg_send![o, setRAddressMode: v];
            });
        }
        if let Some(v) = desc.mip_filter {
            send_get("setMipFilter:", || unsafe {
                let _: () = msg_send![o, setMipFilter: v];
            });
        }
        if let Some(v) = desc.max_anisotropy {
            send_get("setMaxAnisotropy:", || unsafe {
                let _: () = msg_send![o, setMaxAnisotropy: v];
            });
        }
        if let Some(v) = desc.normalized_coordinates {
            send_get("setNormalizedCoordinates:", || unsafe {
                let _: () = msg_send![o, setNormalizedCoordinates: Bool::new(v)];
            });
        }
        if let Some(v) = desc.support_argument_buffers {
            send_get("setSupportArgumentBuffers:", || unsafe {
                let _: () = msg_send![o, setSupportArgumentBuffers: Bool::new(v)];
            });
        }
        if let Some(v) = desc.reduction_mode
            && responds(o, sel!(setReductionMode:))
        {
            send_get("setReductionMode:", || unsafe {
                let _: () = msg_send![o, setReductionMode: v];
            });
        }
        if let Some(v) = desc.lod_min_clamp {
            send_get("setLodMinClamp:", || unsafe {
                let _: () = msg_send![o, setLodMinClamp: v];
            });
        }
        if let Some(v) = desc.lod_max_clamp {
            send_get("setLodMaxClamp:", || unsafe {
                let _: () = msg_send![o, setLodMaxClamp: v];
            });
        }
        if let Some(v) = desc.lod_bias
            && responds(o, sel!(setLodBias:))
        {
            send_get("setLodBias:", || unsafe {
                let _: () = msg_send![o, setLodBias: v];
            });
        }
        if let Some(v) = desc.border_color {
            send_get("setBorderColor:", || unsafe {
                let _: () = msg_send![o, setBorderColor: v];
            });
        }
        if let Some(idx) = desc.resource_index
            && responds(o, sel!(setResourceIndex:))
        {
            send_get("setResourceIndex:", || unsafe {
                let _: () = msg_send![o, setResourceIndex: idx];
            });
        }
        let samp: Option<Retained<AnyObject>> =
            send_return("newSamplerStateWithDescriptor:", || unsafe {
                msg_send![self.as_obj(), newSamplerStateWithDescriptor: o]
            })?;
        Ok(samp.map(MetalSamplerState::from_retained))
    }

    fn new_depth_stencil_state(
        &self,
        desc: &DepthStencilDesc,
    ) -> RaiseResult<Option<MetalDepthStencilState>> {
        let cls = get_class(c"MTLDepthStencilDescriptor")
            .unwrap_or_else(|| unreachable_class("MTLDepthStencilDescriptor"));
        let stencil_cls = get_class(c"MTLStencilDescriptor")
            .unwrap_or_else(|| unreachable_class("MTLStencilDescriptor"));
        let dsd: Retained<AnyObject> = send_get("new", || unsafe { msg_send![cls, new] });
        if let Some(v) = desc.depth_compare_function {
            send_get("setDepthCompareFunction:", || unsafe {
                let _: () = msg_send![&*dsd, setDepthCompareFunction: v];
            });
        }
        if let Some(v) = desc.depth_write_enabled {
            send_get("setDepthWriteEnabled:", || unsafe {
                let _: () = msg_send![&*dsd, setDepthWriteEnabled: Bool::new(v)];
            });
        }
        if let Some(ref front) = desc.front {
            let f: Retained<AnyObject> =
                send_get("new", || unsafe { msg_send![stencil_cls, new] });
            apply_stencil_desc(&f, front);
            send_get("setFrontFaceStencil:", || unsafe {
                let _: () = msg_send![&*dsd, setFrontFaceStencil: &*f];
            });
        }
        if let Some(ref back) = desc.back {
            let b: Retained<AnyObject> =
                send_get("new", || unsafe { msg_send![stencil_cls, new] });
            apply_stencil_desc(&b, back);
            send_get("setBackFaceStencil:", || unsafe {
                let _: () = msg_send![&*dsd, setBackFaceStencil: &*b];
            });
        }
        let state: Option<Retained<AnyObject>> =
            send_return("newDepthStencilStateWithDescriptor:", || unsafe {
                msg_send![self.as_obj(), newDepthStencilStateWithDescriptor: &*dsd]
            })?;
        Ok(state.map(MetalDepthStencilState::from_retained))
    }

    fn new_indirect_command_buffer(
        &self,
        desc: &IcbDesc,
        max_count: u64,
        options: u64,
    ) -> RaiseResult<Option<MetalIcb>> {
        let cls = get_class(c"MTLIndirectCommandBufferDescriptor")
            .unwrap_or_else(|| unreachable_class("MTLIndirectCommandBufferDescriptor"));
        let d: Retained<AnyObject> = send_get("new", || unsafe { msg_send![cls, new] });
        let o = &*d;
        send_get("icbDescriptor", || unsafe {
            let _: () = msg_send![o, setCommandTypes: desc.command_types];
            let _: () =
                msg_send![o, setMaxVertexBufferBindCount: desc.max_vertex_buffer_bind_count];
            let _: () =
                msg_send![o, setMaxFragmentBufferBindCount: desc.max_fragment_buffer_bind_count];
            let _: () =
                msg_send![o, setMaxKernelBufferBindCount: desc.max_kernel_buffer_bind_count];
            let _: () =
                msg_send![o, setMaxObjectBufferBindCount: desc.max_object_buffer_bind_count];
            let _: () = msg_send![o, setMaxMeshBufferBindCount: desc.max_mesh_buffer_bind_count];
            let _: () = msg_send![
                o,
                setMaxKernelThreadgroupMemoryBindCount: desc.max_kernel_threadgroup_memory_bind_count
            ];
            let _: () = msg_send![
                o,
                setMaxObjectThreadgroupMemoryBindCount: desc.max_object_threadgroup_memory_bind_count
            ];
            let _: () =
                msg_send![o, setInheritPipelineState: Bool::new(desc.inherit_pipeline_state)];
            let _: () = msg_send![o, setInheritBuffers: Bool::new(desc.inherit_buffers)];
            let _: () = msg_send![o, setSupportRayTracing: Bool::new(desc.support_ray_tracing)];
            let _: () = msg_send![
                o,
                setSupportDynamicAttributeStride: Bool::new(desc.support_dynamic_attribute_stride)
            ];
        });
        if responds(o, sel!(setMaxScissorRectCount:)) {
            send_get("setMaxScissorRectCount:", || unsafe {
                let _: () = msg_send![o, setMaxScissorRectCount: desc.max_scissor_rect_count];
            });
        }
        if responds(o, sel!(setMaxViewportCount:)) {
            send_get("setMaxViewportCount:", || unsafe {
                let _: () = msg_send![o, setMaxViewportCount: desc.max_viewport_count];
            });
        }
        if responds(o, sel!(setInheritStencilReferenceValues:)) {
            send_get("setInheritStencilReferenceValues:", || unsafe {
                let _: () = msg_send![
                    o,
                    setInheritStencilReferenceValues: Bool::new(desc.inherit_stencil_reference_values)
                ];
            });
        }
        if responds(o, sel!(setInheritDepthTestBounds:)) {
            send_get("setInheritDepthTestBounds:", || unsafe {
                let _: () = msg_send![
                    o,
                    setInheritDepthTestBounds: Bool::new(desc.inherit_depth_test_bounds)
                ];
            });
        }
        if responds(o, sel!(setInheritScissorRects:)) {
            send_get("setInheritScissorRects:", || unsafe {
                let _: () =
                    msg_send![o, setInheritScissorRects: Bool::new(desc.inherit_scissor_rects)];
            });
        }
        if responds(o, sel!(setInheritViewports:)) {
            send_get("setInheritViewports:", || unsafe {
                let _: () = msg_send![o, setInheritViewports: Bool::new(desc.inherit_viewports)];
            });
        }
        if responds(o, sel!(setInheritBlendColor:)) {
            send_get("setInheritBlendColor:", || unsafe {
                let _: () =
                    msg_send![o, setInheritBlendColor: Bool::new(desc.inherit_blend_color)];
            });
        }
        if responds(o, sel!(setAllowOverrideRenderStates:)) {
            send_get("setAllowOverrideRenderStates:", || unsafe {
                let _: () =
                    msg_send![o, setAllowOverrideRenderStates: desc.allow_override_render_states];
            });
        }
        if responds(o, sel!(setInheritDepthStencilState:)) {
            send_get("setInheritDepthStencilState:", || unsafe {
                let _: () = msg_send![
                    o,
                    setInheritDepthStencilState: Bool::new(desc.inherit_depth_stencil_state)
                ];
            });
        }
        if responds(o, sel!(setInheritDepthBias:)) {
            send_get("setInheritDepthBias:", || unsafe {
                let _: () = msg_send![o, setInheritDepthBias: Bool::new(desc.inherit_depth_bias)];
            });
        }
        if responds(o, sel!(setInheritDepthClipMode:)) {
            send_get("setInheritDepthClipMode:", || unsafe {
                let _: () =
                    msg_send![o, setInheritDepthClipMode: Bool::new(desc.inherit_depth_clip_mode)];
            });
        }
        if responds(o, sel!(setInheritCullMode:)) {
            send_get("setInheritCullMode:", || unsafe {
                let _: () = msg_send![o, setInheritCullMode: Bool::new(desc.inherit_cull_mode)];
            });
        }
        if responds(o, sel!(setInheritFrontFacingWinding:)) {
            send_get("setInheritFrontFacingWinding:", || unsafe {
                let _: () = msg_send![
                    o,
                    setInheritFrontFacingWinding: Bool::new(desc.inherit_front_facing_winding)
                ];
            });
        }
        if responds(o, sel!(setInheritTriangleFillMode:)) {
            send_get("setInheritTriangleFillMode:", || unsafe {
                let _: () = msg_send![
                    o,
                    setInheritTriangleFillMode: Bool::new(desc.inherit_triangle_fill_mode)
                ];
            });
        }
        if let Some(idx) = desc.resource_index
            && responds(o, sel!(setResourceIndex:))
        {
            send_get("setResourceIndex:", || unsafe {
                let _: () = msg_send![o, setResourceIndex: idx];
            });
        }

        let icb: Option<Retained<AnyObject>> = send_return(
            "newIndirectCommandBufferWithDescriptor:maxCommandCount:options:",
            || unsafe {
                msg_send![
                    self.as_obj(),
                    newIndirectCommandBufferWithDescriptor: o,
                    maxCommandCount: max_count,
                    options: options
                ]
            },
        )?;
        Ok(icb.map(MetalIcb::from_retained))
    }

    fn new_render_pipeline_state(
        &self,
        desc: &RenderPipelineDesc<'_, MetalPlatform>,
    ) -> Result<Option<MetalRenderPipeline>, NsErrorText> {
        let cls = get_class(c"MTLRenderPipelineDescriptor")
            .unwrap_or_else(|| unreachable_class("MTLRenderPipelineDescriptor"));
        autoreleasepool(|_| {
            let pd: Retained<AnyObject> = send_get("new", || unsafe { msg_send![cls, new] });
            let o = &*pd;
            if let Some(label) = desc.label {
                let s = ns_string(label);
                send_get("setLabel:", || unsafe {
                    let _: () = msg_send![o, setLabel: &*s];
                });
            }
            send_get("setVertexFunction:", || unsafe {
                let _: () = msg_send![o, setVertexFunction: desc.vertex.as_obj()];
                let _: () = msg_send![o, setFragmentFunction: desc.fragment.as_obj()];
            });
            let colors: Retained<AnyObject> =
                send_get("colorAttachments", || unsafe { msg_send![o, colorAttachments] });
            let c0: Retained<AnyObject> = send_get("objectAtIndexedSubscript:", || unsafe {
                msg_send![&*colors, objectAtIndexedSubscript: 0u64]
            });
            send_get("setPixelFormat:", || unsafe {
                let _: () = msg_send![&*c0, setPixelFormat: desc.color0_pixel_format];
            });
            if let Some((idx, force)) = desc.resource_index {
                if responds(o, sel!(setResourceIndex:)) {
                    send_get("setResourceIndex:", || unsafe {
                        let _: () = msg_send![o, setResourceIndex: idx];
                    });
                }
                if responds(o, sel!(setForceResourceIndex:)) {
                    send_get("setForceResourceIndex:", || unsafe {
                        let _: () = msg_send![o, setForceResourceIndex: Bool::new(force)];
                    });
                }
            }
            let mut err: *mut AnyObject = std::ptr::null_mut();
            let ps: Option<Retained<AnyObject>> =
                send_get("newRenderPipelineStateWithDescriptor:error:", || unsafe {
                    msg_send![
                        self.as_obj(),
                        newRenderPipelineStateWithDescriptor: o,
                        error: &mut err
                    ]
                });
            match ps {
                Some(p) => Ok(Some(MetalRenderPipeline::from_retained(p))),
                None => {
                    if err.is_null() {
                        Ok(None)
                    } else {
                        Err(unsafe { ns_error_to_text(err) })
                    }
                }
            }
        })
    }

    fn new_render_pipeline_state_full(
        &self,
        desc: &FullRenderPipelineDesc<'_, MetalPlatform>,
    ) -> Result<Option<MetalRenderPipeline>, NsErrorText> {
        let cls = get_class(c"MTLRenderPipelineDescriptor")
            .unwrap_or_else(|| unreachable_class("MTLRenderPipelineDescriptor"));
        autoreleasepool(|_| {
            let pd: Retained<AnyObject> = send_get("new", || unsafe { msg_send![cls, new] });
            let o = &*pd;
            if let Some(label) = desc.label {
                let s = ns_string(label);
                send_get("setLabel:", || unsafe {
                    let _: () = msg_send![o, setLabel: &*s];
                });
            }
            send_get("setVertexFunction:", || unsafe {
                let _: () = msg_send![o, setVertexFunction: desc.vertex.as_obj()];
                if let Some(f) = desc.fragment {
                    let _: () = msg_send![o, setFragmentFunction: f.as_obj()];
                }
            });
            if let Some(ref vd) = desc.vertex_descriptor {
                let mtl_vd = build_vertex_descriptor(vd);
                send_get("setVertexDescriptor:", || unsafe {
                    let _: () = msg_send![o, setVertexDescriptor: &*mtl_vd];
                });
            }
            let colors: Retained<AnyObject> =
                send_get("colorAttachments", || unsafe { msg_send![o, colorAttachments] });
            apply_color_attachments(&colors, &desc.colors);
            send_get("renderPipelineProps", || unsafe {
                let _: () = msg_send![o, setDepthAttachmentPixelFormat: desc.depth_pixel_format];
                let _: () =
                    msg_send![o, setStencilAttachmentPixelFormat: desc.stencil_pixel_format];
                let _: () = msg_send![o, setRasterSampleCount: desc.raster_sample_count];
                let _: () =
                    msg_send![o, setAlphaToCoverageEnabled: Bool::new(desc.alpha_to_coverage)];
                let _: () = msg_send![o, setAlphaToOneEnabled: Bool::new(desc.alpha_to_one)];
                let _: () =
                    msg_send![o, setRasterizationEnabled: Bool::new(desc.rasterization_enabled)];
                let _: () = msg_send![o, setInputPrimitiveTopology: desc.input_primitive_topology];
                let _: () =
                    msg_send![o, setMaxVertexAmplificationCount: desc.max_vertex_amplification_count];
                let _: () = msg_send![
                    o,
                    setSupportIndirectCommandBuffers: Bool::new(desc.support_indirect_command_buffers)
                ];
            });
            if let Some(lf) = build_linked_functions(&desc.vertex_linked) {
                send_get("setVertexLinkedFunctions:", || unsafe {
                    let _: () = msg_send![o, setVertexLinkedFunctions: &*lf];
                });
            }
            if let Some(lf) = build_linked_functions(&desc.fragment_linked) {
                send_get("setFragmentLinkedFunctions:", || unsafe {
                    let _: () = msg_send![o, setFragmentLinkedFunctions: &*lf];
                });
            }
            if let Some(ref ps) = desc.private_state {
                if responds(o, sel!(setOpenGLModeEnabled:)) {
                    send_get("setOpenGLModeEnabled:", || unsafe {
                        let _: () =
                            msg_send![o, setOpenGLModeEnabled: Bool::new(ps.open_gl_mode_enabled)];
                    });
                }
                if responds(o, sel!(setSampleMask:)) {
                    send_get("setSampleMask:", || unsafe {
                        let _: () = msg_send![o, setSampleMask: ps.sample_mask];
                    });
                }
                if responds(o, sel!(setSampleCoverage:)) {
                    send_get("setSampleCoverage:", || unsafe {
                        let _: () = msg_send![o, setSampleCoverage: ps.sample_coverage];
                    });
                }
                if responds(o, sel!(setSampleCoverageInvert:)) {
                    send_get("setSampleCoverageInvert:", || unsafe {
                        let _: () = msg_send![
                            o,
                            setSampleCoverageInvert: Bool::new(ps.sample_coverage_invert)
                        ];
                    });
                }
                if responds(o, sel!(setLogicOperationEnabled:)) {
                    send_get("setLogicOperationEnabled:", || unsafe {
                        let _: () = msg_send![
                            o,
                            setLogicOperationEnabled: Bool::new(ps.logic_operation_enabled)
                        ];
                    });
                }
                if responds(o, sel!(setLogicOperation:)) {
                    send_get("setLogicOperation:", || unsafe {
                        let _: () = msg_send![o, setLogicOperation: ps.logic_operation];
                    });
                }
                if responds(o, sel!(setDepthStencilWriteDisabled:)) {
                    send_get("setDepthStencilWriteDisabled:", || unsafe {
                        let _: () = msg_send![
                            o,
                            setDepthStencilWriteDisabled: Bool::new(ps.depth_stencil_write_disabled)
                        ];
                    });
                }
            }
            let t = &desc.tessellation;
            send_get("tessellation", || unsafe {
                let _: () = msg_send![o, setTessellationPartitionMode: t.partition_mode];
                let _: () = msg_send![o, setMaxTessellationFactor: t.max_factor];
                let _: () = msg_send![
                    o,
                    setTessellationFactorScaleEnabled: Bool::new(t.factor_scale_enabled)
                ];
                let _: () = msg_send![o, setTessellationFactorFormat: t.factor_format];
                let _: () =
                    msg_send![o, setTessellationControlPointIndexType: t.control_point_index_type];
                let _: () =
                    msg_send![o, setTessellationFactorStepFunction: t.factor_step_function];
                let _: () = msg_send![o, setTessellationOutputWindingOrder: t.output_winding];
            });
            if responds(o, sel!(setMaxVertexCallStackDepth:)) {
                send_get("setMaxVertexCallStackDepth:", || unsafe {
                    let _: () =
                        msg_send![o, setMaxVertexCallStackDepth: desc.max_vertex_call_stack_depth];
                });
            }
            if responds(o, sel!(setMaxFragmentCallStackDepth:)) {
                send_get("setMaxFragmentCallStackDepth:", || unsafe {
                    let _: () = msg_send![
                        o,
                        setMaxFragmentCallStackDepth: desc.max_fragment_call_stack_depth
                    ];
                });
            }
            let mut err: *mut AnyObject = std::ptr::null_mut();
            let ps: Option<Retained<AnyObject>> =
                send_get("newRenderPipelineStateWithDescriptor:error:", || unsafe {
                    msg_send![
                        self.as_obj(),
                        newRenderPipelineStateWithDescriptor: o,
                        error: &mut err
                    ]
                });
            match ps {
                Some(p) => Ok(Some(MetalRenderPipeline::from_retained(p))),
                None => {
                    if err.is_null() {
                        Ok(None)
                    } else {
                        Err(unsafe { ns_error_to_text(err) })
                    }
                }
            }
        })
    }

    fn new_mesh_render_pipeline_state_full(
        &self,
        desc: &FullMeshRenderPipelineDesc<'_, MetalPlatform>,
    ) -> Result<Option<MetalRenderPipeline>, NsErrorText> {
        let Some(cls) = get_class(c"MTLMeshRenderPipelineDescriptor") else {
            return Err(NsErrorText {
                domain: "Metal".to_owned(),
                code: 1,
                description: "MTLMeshRenderPipelineDescriptor unavailable".to_owned(),
            });
        };
        autoreleasepool(|_| {
            let pd: Retained<AnyObject> = send_get("new", || unsafe { msg_send![cls, new] });
            let o = &*pd;
            if let Some(label) = desc.label {
                let s = ns_string(label);
                send_get("setLabel:", || unsafe {
                    let _: () = msg_send![o, setLabel: &*s];
                });
            }
            send_get("meshFunctions", || unsafe {
                if let Some(obj) = desc.object {
                    let _: () = msg_send![o, setObjectFunction: obj.as_obj()];
                }
                let _: () = msg_send![o, setMeshFunction: desc.mesh.as_obj()];
                if let Some(f) = desc.fragment {
                    let _: () = msg_send![o, setFragmentFunction: f.as_obj()];
                }
            });
            let colors: Retained<AnyObject> =
                send_get("colorAttachments", || unsafe { msg_send![o, colorAttachments] });
            apply_color_attachments(&colors, &desc.colors);
            send_get("meshPipelineProps", || unsafe {
                let _: () = msg_send![o, setDepthAttachmentPixelFormat: desc.depth_pixel_format];
                let _: () =
                    msg_send![o, setStencilAttachmentPixelFormat: desc.stencil_pixel_format];
                let _: () = msg_send![o, setRasterSampleCount: desc.raster_sample_count];
                let _: () =
                    msg_send![o, setAlphaToCoverageEnabled: Bool::new(desc.alpha_to_coverage)];
                let _: () = msg_send![o, setAlphaToOneEnabled: Bool::new(desc.alpha_to_one)];
                let _: () =
                    msg_send![o, setRasterizationEnabled: Bool::new(desc.rasterization_enabled)];
                if desc.max_total_threads_per_object_threadgroup != 0 {
                    let _: () = msg_send![
                        o,
                        setMaxTotalThreadsPerObjectThreadgroup: desc.max_total_threads_per_object_threadgroup
                    ];
                }
                if desc.max_total_threads_per_mesh_threadgroup != 0 {
                    let _: () = msg_send![
                        o,
                        setMaxTotalThreadsPerMeshThreadgroup: desc.max_total_threads_per_mesh_threadgroup
                    ];
                }
                if desc.max_total_threadgroups_per_mesh_grid != 0 {
                    let _: () = msg_send![
                        o,
                        setMaxTotalThreadgroupsPerMeshGrid: desc.max_total_threadgroups_per_mesh_grid
                    ];
                }
                let _: () = msg_send![
                    o,
                    setObjectThreadgroupSizeIsMultipleOfThreadExecutionWidth:
                        Bool::new(desc.object_threadgroup_size_is_multiple_of_execution_width)
                ];
                let _: () = msg_send![
                    o,
                    setMeshThreadgroupSizeIsMultipleOfThreadExecutionWidth:
                        Bool::new(desc.mesh_threadgroup_size_is_multiple_of_execution_width)
                ];
                if desc.payload_memory_length != 0 {
                    let _: () = msg_send![o, setPayloadMemoryLength: desc.payload_memory_length];
                }
                let _: () =
                    msg_send![o, setMaxVertexAmplificationCount: desc.max_vertex_amplification_count];
                let req_obj = desc.required_threads_per_object_threadgroup;
                if (req_obj.width | req_obj.height | req_obj.depth) != 0
                    && responds(o, sel!(setRequiredThreadsPerObjectThreadgroup:))
                {
                    let _: () =
                        msg_send![o, setRequiredThreadsPerObjectThreadgroup: to_mtl_size(req_obj)];
                }
                let req_mesh = desc.required_threads_per_mesh_threadgroup;
                if (req_mesh.width | req_mesh.height | req_mesh.depth) != 0
                    && responds(o, sel!(setRequiredThreadsPerMeshThreadgroup:))
                {
                    let _: () =
                        msg_send![o, setRequiredThreadsPerMeshThreadgroup: to_mtl_size(req_mesh)];
                }
                let _: () = msg_send![
                    o,
                    setSupportIndirectCommandBuffers: Bool::new(desc.support_indirect_command_buffers)
                ];
            });
            if let Some(lf) = build_linked_functions(&desc.object_linked) {
                send_get("setObjectLinkedFunctions:", || unsafe {
                    let _: () = msg_send![o, setObjectLinkedFunctions: &*lf];
                });
            }
            if let Some(lf) = build_linked_functions(&desc.mesh_linked) {
                send_get("setMeshLinkedFunctions:", || unsafe {
                    let _: () = msg_send![o, setMeshLinkedFunctions: &*lf];
                });
            }
            if let Some(lf) = build_linked_functions(&desc.fragment_linked) {
                send_get("setFragmentLinkedFunctions:", || unsafe {
                    let _: () = msg_send![o, setFragmentLinkedFunctions: &*lf];
                });
            }
            let mut err: *mut AnyObject = std::ptr::null_mut();
            let ps: Option<Retained<AnyObject>> = send_get(
                "newRenderPipelineStateWithMeshDescriptor:options:reflection:error:",
                || unsafe {
                    msg_send![
                        self.as_obj(),
                        newRenderPipelineStateWithMeshDescriptor: o,
                        options: 0u64,
                        reflection: std::ptr::null_mut::<*mut AnyObject>(),
                        error: &mut err
                    ]
                },
            );
            match ps {
                Some(p) => Ok(Some(MetalRenderPipeline::from_retained(p))),
                None => {
                    if err.is_null() {
                        Ok(None)
                    } else {
                        Err(unsafe { ns_error_to_text(err) })
                    }
                }
            }
        })
    }

    fn new_compute_pipeline_state_full(
        &self,
        desc: &FullComputePipelineDesc<'_, MetalPlatform>,
    ) -> Result<Option<MetalComputePipeline>, NsErrorText> {
        let cls = get_class(c"MTLComputePipelineDescriptor")
            .unwrap_or_else(|| unreachable_class("MTLComputePipelineDescriptor"));
        autoreleasepool(|_| {
            let pd: Retained<AnyObject> = send_get("new", || unsafe { msg_send![cls, new] });
            let o = &*pd;
            if let Some(label) = desc.label {
                let s = ns_string(label);
                send_get("setLabel:", || unsafe {
                    let _: () = msg_send![o, setLabel: &*s];
                });
            }
            send_get("computePipelineProps", || unsafe {
                let _: () = msg_send![o, setComputeFunction: desc.function.as_obj()];
                let _: () = msg_send![
                    o,
                    setThreadGroupSizeIsMultipleOfThreadExecutionWidth:
                        Bool::new(desc.threadgroup_size_is_multiple_of_execution_width)
                ];
                if desc.max_total_threads_per_threadgroup != 0 {
                    let _: () = msg_send![
                        o,
                        setMaxTotalThreadsPerThreadgroup: desc.max_total_threads_per_threadgroup
                    ];
                }
                let _: () = msg_send![o, setMaxCallStackDepth: desc.max_call_stack_depth];
                let _: () = msg_send![
                    o,
                    setSupportIndirectCommandBuffers: Bool::new(desc.support_indirect_command_buffers)
                ];
            });
            if let Some(ref si) = desc.stage_input {
                let mtl_si = build_stage_input_descriptor(si);
                send_get("setStageInputDescriptor:", || unsafe {
                    let _: () = msg_send![o, setStageInputDescriptor: &*mtl_si];
                });
            }
            if let Some(lf) = build_linked_functions(&desc.linked) {
                send_get("setLinkedFunctions:", || unsafe {
                    let _: () = msg_send![o, setLinkedFunctions: &*lf];
                });
            }
            if !desc.libraries.is_empty() {
                let mut ptrs: Vec<*const AnyObject> = Vec::new();
                for dl in &desc.libraries.preloaded {
                    ptrs.push(dl.as_ptr().cast_const());
                }
                for (_, dl) in &desc.libraries.loaded {
                    ptrs.push(dl.as_ptr().cast_const());
                }
                if !ptrs.is_empty() {
                    let arr = unsafe { ns_array_from_ptrs(&ptrs) };
                    send_get("setPreloadedLibraries:", || unsafe {
                        let _: () = msg_send![o, setPreloadedLibraries: &*arr];
                    });
                }
            }
            if desc.open_cl_mode && responds(o, sel!(setOpenCLModeEnabled:)) {
                send_get("setOpenCLModeEnabled:", || unsafe {
                    let _: () = msg_send![o, setOpenCLModeEnabled: Bool::new(true)];
                });
            }
            let mut err: *mut AnyObject = std::ptr::null_mut();
            let ps: Option<Retained<AnyObject>> = send_get(
                "newComputePipelineStateWithDescriptor:options:reflection:error:",
                || unsafe {
                    msg_send![
                        self.as_obj(),
                        newComputePipelineStateWithDescriptor: o,
                        options: 0u64,
                        reflection: std::ptr::null_mut::<*mut AnyObject>(),
                        error: &mut err
                    ]
                },
            );
            match ps {
                Some(p) => Ok(Some(MetalComputePipeline::from_retained(p))),
                None => {
                    if err.is_null() {
                        Ok(None)
                    } else {
                        Err(unsafe { ns_error_to_text(err) })
                    }
                }
            }
        })
    }

    fn wait_idle(&self) {
        let _ = self.inner.tracker.wait_idle(std::time::Duration::from_secs(5));
    }
}
