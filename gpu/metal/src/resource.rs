//! Metal resource and state object wrappers: buffers, textures, heaps, samplers,
//! depth-stencil states, libraries, functions, pipelines, fences, and events.

#![allow(unsafe_code)]

use std::ffi::c_void;
use std::sync::Arc;

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyObject, Bool};
use objc2::{msg_send, sel};
use parking_lot::Mutex;

use reims_vgpu_vulkan::core::host::HostPtr;
use reims_vgpu_vulkan::core::platform::descriptor::TextureDescriptor as _;
use reims_vgpu_vulkan::core::platform::device::{GpuDevice as _, NoCopyDeallocator};
use reims_vgpu_vulkan::core::platform::resource::{
    Buffer, ComputePipeline, DepthStencilState, FunctionConstant, GpuResource, Heap, Library,
    RenderPipeline, SamplerState, Texture,
};
use reims_vgpu_vulkan::core::platform::types::{MtlRegion, MtlSize, NsRange, Swizzle};
use reims_vgpu_vulkan::core::platform::values::SurfacePlane;
use reims_vgpu_vulkan::core::platform::{Handle, HostRange, ObjId};
use reims_vgpu_vulkan::core::raise::{OnFault, RaiseResult};

use crate::MetalPlatform;
use crate::descriptor::MetalTextureDescriptor;
use crate::device::MetalDevice;
use crate::function_table::MetalVisibleFunctionTable;
use crate::objc_util::{
    ObjHandle, define_mtl_handle, get_class, get_gpu_resource_id, get_resource_index,
    get_unique_identifier, ns_string, ns_string_to_rust, responds, send_get, send_raise,
    send_return, to_mtl_origin, to_mtl_region, to_mtl_size, to_ns_range, to_swizzle,
    unreachable_class,
};

define_mtl_handle! {
    /// Wrapper around `id<MTLSamplerState>`.
    pub struct MetalSamplerState;
    /// Wrapper around `id<MTLDepthStencilState>`.
    pub struct MetalDepthStencilState;
    /// Wrapper around `id<MTLFence>`.
    pub struct MetalFence;
    /// Wrapper around `id<MTLEvent>`.
    pub struct MetalEvent;
    /// Wrapper around `MTLSharedTextureHandle`.
    pub struct MetalSharedTextureHandle;
    /// Wrapper around `id<MTLLibrary>`.
    pub struct MetalLibrary;
    /// Wrapper around `id<MTLFunction>`.
    pub struct MetalFunction;
    /// Wrapper around `id<MTLFunctionHandle>`.
    pub struct MetalFunctionHandle;
    /// Wrapper around `id<MTLDynamicLibrary>`.
    pub struct MetalDynamicLibrary;
    /// Wrapper around `id<MTLComputePipelineState>`.
    pub struct MetalComputePipeline;
    /// Wrapper around `id<MTLRenderPipelineState>`.
    pub struct MetalRenderPipeline;
}

/// Runs a host-memory heap's `NoCopyDeallocator` once the heap and every resource placed on it
/// have been released.
pub(crate) struct HeapDeallocGuard {
    cb: Mutex<Option<NoCopyDeallocator>>,
}

impl std::fmt::Debug for HeapDeallocGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("HeapDeallocGuard")
    }
}

impl HeapDeallocGuard {
    pub(crate) fn new(deallocator: NoCopyDeallocator) -> Arc<Self> {
        Arc::new(Self {
            cb: Mutex::new(Some(deallocator)),
        })
    }
}

impl Drop for HeapDeallocGuard {
    fn drop(&mut self) {
        if let Some(f) = self.cb.lock().take() {
            f();
        }
    }
}

/// Wrapper around `id<MTLBuffer>` carrying its owning [`MetalDevice`].
#[derive(Debug)]
pub struct MetalBuffer {
    obj: ObjHandle,
    device: MetalDevice,
    heap_guard: Option<Arc<HeapDeallocGuard>>,
}

impl MetalBuffer {
    pub(crate) fn new(obj: Retained<AnyObject>, device: MetalDevice) -> Self {
        Self {
            obj: ObjHandle::from_retained(obj),
            device,
            heap_guard: None,
        }
    }

    pub(crate) fn new_from_heap(
        obj: Retained<AnyObject>,
        device: MetalDevice,
        heap_guard: Option<Arc<HeapDeallocGuard>>,
    ) -> Self {
        Self {
            obj: ObjHandle::from_retained(obj),
            device,
            heap_guard,
        }
    }

    #[inline]
    pub(crate) fn as_obj(&self) -> &AnyObject {
        self.obj.as_obj()
    }

    #[inline]
    pub(crate) fn as_ptr(&self) -> *mut AnyObject {
        self.obj.as_ptr()
    }
}

impl Handle for MetalBuffer {
    fn clone_ref(&self) -> Self {
        Self {
            obj: self.obj.clone_ref(),
            device: self.device.clone_ref(),
            heap_guard: self.heap_guard.clone(),
        }
    }

    fn id(&self) -> ObjId {
        self.obj.id()
    }
}

/// Wrapper around `id<MTLTexture>` carrying its owning [`MetalDevice`].
#[derive(Debug)]
pub struct MetalTexture {
    obj: ObjHandle,
    device: MetalDevice,
    heap_guard: Option<Arc<HeapDeallocGuard>>,
}

impl MetalTexture {
    pub(crate) fn new(obj: Retained<AnyObject>, device: MetalDevice) -> Self {
        Self {
            obj: ObjHandle::from_retained(obj),
            device,
            heap_guard: None,
        }
    }

    pub(crate) fn new_from_heap(
        obj: Retained<AnyObject>,
        device: MetalDevice,
        heap_guard: Option<Arc<HeapDeallocGuard>>,
    ) -> Self {
        Self {
            obj: ObjHandle::from_retained(obj),
            device,
            heap_guard,
        }
    }

    #[inline]
    pub(crate) fn as_obj(&self) -> &AnyObject {
        self.obj.as_obj()
    }

    #[inline]
    pub(crate) fn as_ptr(&self) -> *mut AnyObject {
        self.obj.as_ptr()
    }

    /// Reads the whole 2D texture (level 0, slice 0) into `dst` with row pitch `bytes_per_row`.
    /// Works for both `Shared` and `Private` textures (Private uses a temporary blit to a
    /// Shared buffer).
    pub fn read_pixels(&self, dst: &mut [u8], bytes_per_row: usize) {
        let w = self.width();
        let h = self.height();
        if w == 0 || h == 0 || bytes_per_row == 0 {
            return;
        }
        let needed = (h as usize).saturating_mul(bytes_per_row);
        if dst.len() < needed {
            return;
        }
        let region = to_mtl_region(MtlRegion::new(
            reims_vgpu_vulkan::core::platform::types::MtlOrigin::new(0, 0, 0),
            MtlSize::new(w, h, 1),
        ));
        if self.storage_mode() == 0 {
            // MTLStorageModeShared: direct CPU readback.
            let _ = send_return("getBytes:bytesPerRow:fromRegion:mipmapLevel:", || unsafe {
                let _: () = msg_send![
                    self.as_obj(),
                    getBytes: dst.as_mut_ptr().cast::<c_void>(),
                    bytesPerRow: bytes_per_row,
                    fromRegion: region,
                    mipmapLevel: 0u64
                ];
            });
            return;
        }

        // Private / Managed texture: blit to a temporary Shared buffer on a helper queue.
        let Some(staging) = self
            .device
            .new_buffer_of_length(OnFault::Return, needed as u64, 0)
            .ok()
            .flatten()
        else {
            return;
        };
        let Some(queue) = self.device.readback_queue() else {
            return;
        };
        autoreleasepool(|_| {
            let cb: Option<Retained<AnyObject>> = send_get("commandBuffer", || unsafe {
                msg_send![queue.as_obj(), commandBuffer]
            });
            let Some(cb) = cb else {
                return;
            };
            let blit: Option<Retained<AnyObject>> = send_get("blitCommandEncoder", || unsafe {
                msg_send![&*cb, blitCommandEncoder]
            });
            let Some(blit) = blit else {
                return;
            };
            let origin = to_mtl_origin(reims_vgpu_vulkan::core::platform::types::MtlOrigin::new(
                0, 0, 0,
            ));
            let size = to_mtl_size(MtlSize::new(w, h, 1));
            send_get("copyFromTexture:toBuffer:", || unsafe {
                let _: () = msg_send![
                    &*blit,
                    copyFromTexture: self.as_obj(),
                    sourceSlice: 0u64,
                    sourceLevel: 0u64,
                    sourceOrigin: origin,
                    sourceSize: size,
                    toBuffer: staging.as_obj(),
                    destinationOffset: 0u64,
                    destinationBytesPerRow: bytes_per_row as u64,
                    destinationBytesPerImage: needed as u64
                ];
                let _: () = msg_send![&*blit, endEncoding];
                let _: () = msg_send![&*cb, commit];
                let _: () = msg_send![&*cb, waitUntilCompleted];
            });
            let src = staging.contents().as_ptr::<u8>();
            if !src.is_null() {
                // SAFETY: `staging` is a Shared buffer of `needed` bytes and the blit completed.
                unsafe {
                    std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), needed);
                }
            }
        });
    }
}

impl Handle for MetalTexture {
    fn clone_ref(&self) -> Self {
        Self {
            obj: self.obj.clone_ref(),
            device: self.device.clone_ref(),
            heap_guard: self.heap_guard.clone(),
        }
    }

    fn id(&self) -> ObjId {
        self.obj.id()
    }
}

/// Wrapper around `id<MTLHeap>` carrying its owning [`MetalDevice`].
#[derive(Debug)]
pub struct MetalHeap {
    obj: ObjHandle,
    device: MetalDevice,
    heap_guard: Option<Arc<HeapDeallocGuard>>,
}

impl MetalHeap {
    pub(crate) fn new(
        obj: Retained<AnyObject>,
        device: MetalDevice,
        heap_guard: Option<Arc<HeapDeallocGuard>>,
    ) -> Self {
        Self {
            obj: ObjHandle::from_retained(obj),
            device,
            heap_guard,
        }
    }

    #[inline]
    pub(crate) fn as_obj(&self) -> &AnyObject {
        self.obj.as_obj()
    }

    #[inline]
    pub(crate) fn as_ptr(&self) -> *mut AnyObject {
        self.obj.as_ptr()
    }
}

impl Handle for MetalHeap {
    fn clone_ref(&self) -> Self {
        Self {
            obj: self.obj.clone_ref(),
            device: self.device.clone_ref(),
            heap_guard: self.heap_guard.clone(),
        }
    }

    fn id(&self) -> ObjId {
        self.obj.id()
    }
}

// ---- Common `MTLResource` helpers ----

fn resource_options_of(obj: &AnyObject) -> u64 {
    send_get("resourceOptions", || unsafe {
        msg_send![obj, resourceOptions]
    })
}

fn storage_mode_of(obj: &AnyObject) -> u64 {
    send_get("storageMode", || unsafe { msg_send![obj, storageMode] })
}

fn set_label_of(obj: &AnyObject, label: &str) -> RaiseResult<()> {
    autoreleasepool(|_| {
        let s = ns_string(label);
        send_return("setLabel:", || unsafe {
            let _: () = msg_send![obj, setLabel: &*s];
        })
    })
}

fn set_purgeable_state_of(obj: &AnyObject, state: u64) -> RaiseResult<u64> {
    send_return("setPurgeableState:", || unsafe {
        msg_send![obj, setPurgeableState: state]
    })
}

impl GpuResource<MetalPlatform> for MetalBuffer {
    fn device(&self) -> Option<MetalDevice> {
        Some(self.device.clone_ref())
    }

    fn resource_options(&self) -> u64 {
        resource_options_of(self.as_obj())
    }

    fn set_label(&self, label: &str) -> RaiseResult<()> {
        set_label_of(self.as_obj(), label)
    }

    fn set_purgeable_state(&self, state: u64) -> RaiseResult<u64> {
        set_purgeable_state_of(self.as_obj(), state)
    }

    fn storage_mode(&self) -> u64 {
        storage_mode_of(self.as_obj())
    }
}

/// Validates parameters for `-[MTLBuffer newTextureWithDescriptor:offset:bytesPerRow:]` so Metal's
/// validation assertions cannot abort-trap the process on misaligned or out-of-bounds descriptors.
fn checked_buffer_texture(
    buf: &MetalBuffer,
    on: OnFault,
    descriptor: &MetalTextureDescriptor,
    offset: u64,
    bytes_per_row: u64,
) -> RaiseResult<Option<MetalTexture>> {
    let fmt = descriptor.pixel_format();
    let tex_type = descriptor.texture_type();
    let w = descriptor.width();
    let h = descriptor.height();
    let mips = descriptor.mipmap_level_count();
    // Linear buffer textures in Metal only support 2D (2) or TextureBuffer (9) with 1 mip level.
    if (tex_type != 2 && tex_type != 9) || w == 0 || h == 0 || mips != 1 {
        return Ok(None);
    }
    let pfi = buf.device.pixel_format_info(fmt);
    // Compressed formats (flags bit 0x400) cannot back linear buffer textures on Apple Silicon.
    if pfi.flags & 0x400 != 0 || pfi.block_bytes == 0 {
        return Ok(None);
    }
    if tex_type == 2 {
        let min_align = buf.device.safe_min_linear_alignment(fmt);
        if min_align == 0
            || bytes_per_row == 0
            || bytes_per_row % min_align != 0
            || offset % min_align != 0
        {
            log::warn!(
                target: "reims_vgpu_metal",
                "refusing misaligned buffer texture: fmt={fmt} w={w} h={h} offset={offset} bpr={bytes_per_row} align={min_align}"
            );
            return Ok(None);
        }
        let min_row = w.saturating_mul(pfi.block_bytes);
        if bytes_per_row < min_row {
            return Ok(None);
        }
        let needed = (h - 1)
            .saturating_mul(bytes_per_row)
            .saturating_add(min_row);
        if offset.saturating_add(needed) > buf.length() {
            log::warn!(
                target: "reims_vgpu_metal",
                "refusing out-of-bounds buffer texture: offset={offset} needed={needed} buf_len={}",
                buf.length()
            );
            return Ok(None);
        }
    }

    // Ensure the descriptor's storage/cache/hazard options match the backing buffer's options.
    // Metal asserts if textureDesc.storageMode != buffer.storageMode.
    let buf_opts = buf.resource_options();
    let desc_opts = descriptor.resource_options();
    let desc_to_use = if (buf_opts & 0x3f0) != (desc_opts & 0x3f0) {
        let cloned = descriptor.copy_descriptor();
        let synced = (desc_opts & !0x3f0) | (buf_opts & 0x3f0);
        cloned.set_resource_options(synced);
        Some(cloned)
    } else {
        None
    };
    let effective = desc_to_use.as_ref().unwrap_or(descriptor);

    let tex: Option<Retained<AnyObject>> =
        send_raise("newTextureWithDescriptor:offset:bytesPerRow:", on, || unsafe {
            msg_send![
                buf.as_obj(),
                newTextureWithDescriptor: effective.as_obj(),
                offset: offset,
                bytesPerRow: bytes_per_row
            ]
        })?;
    Ok(tex.map(|t| MetalTexture::new_from_heap(t, buf.device.clone_ref(), buf.heap_guard.clone())))
}

impl Buffer<MetalPlatform> for MetalBuffer {
    fn contents(&self) -> HostPtr {
        let p: *mut c_void = send_get("contents", || unsafe {
            msg_send![self.as_obj(), contents]
        });
        HostPtr::from_ptr(p)
    }

    fn did_modify_range(&self, on: OnFault, range: NsRange) -> RaiseResult<()> {
        // On Apple Silicon (unified memory), `didModifyRange:` is only valid on Managed buffers.
        if self.storage_mode() != 1 {
            return Ok(());
        }
        send_raise("didModifyRange:", on, || unsafe {
            let _: () = msg_send![self.as_obj(), didModifyRange: to_ns_range(range)];
        })
    }

    fn gpu_address(&self) -> u64 {
        send_get("gpuAddress", || unsafe {
            msg_send![self.as_obj(), gpuAddress]
        })
    }

    fn length(&self) -> u64 {
        send_get("length", || unsafe { msg_send![self.as_obj(), length] })
    }

    fn new_linear_texture(
        &self,
        descriptor: &MetalTextureDescriptor,
        offset: u64,
        bytes_per_row: u64,
        bytes_per_image: u64,
    ) -> RaiseResult<Option<MetalTexture>> {
        if responds(
            self.as_obj(),
            sel!(newLinearTextureWithDescriptor:offset:bytesPerRow:bytesPerImage:),
        ) {
            let tex: Option<Retained<AnyObject>> = send_return(
                "newLinearTextureWithDescriptor:offset:bytesPerRow:bytesPerImage:",
                || unsafe {
                    msg_send![
                        self.as_obj(),
                        newLinearTextureWithDescriptor: descriptor.as_obj(),
                        offset: offset,
                        bytesPerRow: bytes_per_row,
                        bytesPerImage: bytes_per_image
                    ]
                },
            )?;
            Ok(tex.map(|t| MetalTexture::new(t, self.device.clone_ref())))
        } else {
            checked_buffer_texture(self, OnFault::Return, descriptor, offset, bytes_per_row)
        }
    }

    fn new_texture(
        &self,
        on: OnFault,
        descriptor: &MetalTextureDescriptor,
        offset: u64,
        bytes_per_row: u64,
    ) -> RaiseResult<Option<MetalTexture>> {
        checked_buffer_texture(self, on, descriptor, offset, bytes_per_row)
    }

    fn new_tiled_texture(
        &self,
        descriptor: &MetalTextureDescriptor,
        offset: u64,
        bytes_per_row: u64,
    ) -> RaiseResult<Option<MetalTexture>> {
        if responds(
            self.as_obj(),
            sel!(newTiledTextureWithDescriptor:offset:bytesPerRow:),
        ) {
            let tex: Option<Retained<AnyObject>> = send_return(
                "newTiledTextureWithDescriptor:offset:bytesPerRow:",
                || unsafe {
                    msg_send![
                        self.as_obj(),
                        newTiledTextureWithDescriptor: descriptor.as_obj(),
                        offset: offset,
                        bytesPerRow: bytes_per_row
                    ]
                },
            )?;
            Ok(tex.map(|t| MetalTexture::new(t, self.device.clone_ref())))
        } else {
            checked_buffer_texture(self, OnFault::Return, descriptor, offset, bytes_per_row)
        }
    }

    fn new_texture_over_surface_plane(
        &self,
        on: OnFault,
        descriptor: &MetalTextureDescriptor,
        plane: SurfacePlane,
    ) -> RaiseResult<Option<MetalTexture>> {
        checked_buffer_texture(self, on, descriptor, plane.offset, plane.bytes_per_row)
    }
}

impl GpuResource<MetalPlatform> for MetalTexture {
    fn device(&self) -> Option<MetalDevice> {
        Some(self.device.clone_ref())
    }

    fn resource_options(&self) -> u64 {
        resource_options_of(self.as_obj())
    }

    fn set_label(&self, label: &str) -> RaiseResult<()> {
        set_label_of(self.as_obj(), label)
    }

    fn set_purgeable_state(&self, state: u64) -> RaiseResult<u64> {
        set_purgeable_state_of(self.as_obj(), state)
    }

    fn storage_mode(&self) -> u64 {
        storage_mode_of(self.as_obj())
    }
}

impl Texture<MetalPlatform> for MetalTexture {
    fn array_length(&self) -> u64 {
        send_get("arrayLength", || unsafe {
            msg_send![self.as_obj(), arrayLength]
        })
    }

    fn depth(&self) -> u64 {
        send_get("depth", || unsafe { msg_send![self.as_obj(), depth] })
    }

    fn did_modify_data(&self) {
        if responds(self.as_obj(), sel!(didModifyData)) {
            send_get("didModifyData", || unsafe {
                let _: () = msg_send![self.as_obj(), didModifyData];
            });
        }
    }

    fn gpu_resource_id(&self) -> u64 {
        get_gpu_resource_id(self.as_obj())
    }

    fn height(&self) -> u64 {
        send_get("height", || unsafe { msg_send![self.as_obj(), height] })
    }

    fn is_shareable(&self) -> bool {
        send_get("isShareable", || {
            let b: Bool = unsafe { msg_send![self.as_obj(), isShareable] };
            b.as_bool()
        })
    }

    fn mipmap_level_count(&self) -> u64 {
        send_get("mipmapLevelCount", || unsafe {
            msg_send![self.as_obj(), mipmapLevelCount]
        })
    }

    fn new_shared_texture_handle(&self) -> RaiseResult<Option<MetalSharedTextureHandle>> {
        let h: Option<Retained<AnyObject>> = send_return("newSharedTextureHandle", || unsafe {
            msg_send![self.as_obj(), newSharedTextureHandle]
        })?;
        Ok(h.map(MetalSharedTextureHandle::from_retained))
    }

    fn new_texture_view(&self, pixel_format: u64) -> RaiseResult<Option<MetalTexture>> {
        let t: Option<Retained<AnyObject>> =
            send_return("newTextureViewWithPixelFormat:", || unsafe {
                msg_send![self.as_obj(), newTextureViewWithPixelFormat: pixel_format]
            })?;
        Ok(t.map(|o| MetalTexture::new(o, self.device.clone_ref())))
    }

    fn new_texture_view_at_index(
        &self,
        pixel_format: u64,
        resource_index: u64,
    ) -> RaiseResult<Option<MetalTexture>> {
        if resource_index != 0
            && responds(self.as_obj(), sel!(newTextureViewWithPixelFormat:resourceIndex:))
        {
            let t: Option<Retained<AnyObject>> =
                send_return("newTextureViewWithPixelFormat:resourceIndex:", || unsafe {
                    msg_send![
                        self.as_obj(),
                        newTextureViewWithPixelFormat: pixel_format,
                        resourceIndex: resource_index
                    ]
                })?;
            Ok(t.map(|o| MetalTexture::new(o, self.device.clone_ref())))
        } else {
            self.new_texture_view(pixel_format)
        }
    }

    fn new_texture_subview(
        &self,
        pixel_format: u64,
        texture_type: u64,
        level_range: NsRange,
        slice_range: NsRange,
    ) -> RaiseResult<Option<MetalTexture>> {
        let t: Option<Retained<AnyObject>> = send_return(
            "newTextureViewWithPixelFormat:textureType:levels:slices:",
            || unsafe {
                msg_send![
                    self.as_obj(),
                    newTextureViewWithPixelFormat: pixel_format,
                    textureType: texture_type,
                    levels: to_ns_range(level_range),
                    slices: to_ns_range(slice_range)
                ]
            },
        )?;
        Ok(t.map(|o| MetalTexture::new(o, self.device.clone_ref())))
    }

    fn new_swizzled_texture_subview(
        &self,
        pixel_format: u64,
        texture_type: u64,
        level_range: NsRange,
        slice_range: NsRange,
        swizzle: Swizzle,
    ) -> RaiseResult<Option<MetalTexture>> {
        let t: Option<Retained<AnyObject>> = send_return(
            "newTextureViewWithPixelFormat:textureType:levels:slices:swizzle:",
            || unsafe {
                msg_send![
                    self.as_obj(),
                    newTextureViewWithPixelFormat: pixel_format,
                    textureType: texture_type,
                    levels: to_ns_range(level_range),
                    slices: to_ns_range(slice_range),
                    swizzle: to_swizzle(swizzle)
                ]
            },
        )?;
        Ok(t.map(|o| MetalTexture::new(o, self.device.clone_ref())))
    }

    fn new_swizzled_texture_subview_at_index(
        &self,
        pixel_format: u64,
        texture_type: u64,
        levels: NsRange,
        slices: NsRange,
        swizzle: Swizzle,
        resource_index: u64,
    ) -> RaiseResult<Option<MetalTexture>> {
        if resource_index != 0
            && responds(
                self.as_obj(),
                sel!(newTextureViewWithPixelFormat:textureType:levels:slices:swizzle:resourceIndex:),
            )
        {
            let t: Option<Retained<AnyObject>> = send_return(
                "newTextureViewWithPixelFormat:textureType:levels:slices:swizzle:resourceIndex:",
                || unsafe {
                    msg_send![
                        self.as_obj(),
                        newTextureViewWithPixelFormat: pixel_format,
                        textureType: texture_type,
                        levels: to_ns_range(levels),
                        slices: to_ns_range(slices),
                        swizzle: to_swizzle(swizzle),
                        resourceIndex: resource_index
                    ]
                },
            )?;
            Ok(t.map(|o| MetalTexture::new(o, self.device.clone_ref())))
        } else {
            self.new_swizzled_texture_subview(pixel_format, texture_type, levels, slices, swizzle)
        }
    }

    fn new_texture_subview_at_index(
        &self,
        pixel_format: u64,
        texture_type: u64,
        levels: NsRange,
        slices: NsRange,
        resource_index: u64,
    ) -> RaiseResult<Option<MetalTexture>> {
        if resource_index != 0
            && responds(
                self.as_obj(),
                sel!(newTextureViewWithPixelFormat:textureType:levels:slices:resourceIndex:),
            )
        {
            let t: Option<Retained<AnyObject>> = send_return(
                "newTextureViewWithPixelFormat:textureType:levels:slices:resourceIndex:",
                || unsafe {
                    msg_send![
                        self.as_obj(),
                        newTextureViewWithPixelFormat: pixel_format,
                        textureType: texture_type,
                        levels: to_ns_range(levels),
                        slices: to_ns_range(slices),
                        resourceIndex: resource_index
                    ]
                },
            )?;
            Ok(t.map(|o| MetalTexture::new(o, self.device.clone_ref())))
        } else {
            self.new_texture_subview(pixel_format, texture_type, levels, slices)
        }
    }

    fn pixel_format(&self) -> u64 {
        send_get("pixelFormat", || unsafe {
            msg_send![self.as_obj(), pixelFormat]
        })
    }

    fn protection_options(&self) -> u64 {
        if !responds(self.as_obj(), sel!(protectionOptions)) {
            return 0;
        }
        send_get("protectionOptions", || unsafe {
            msg_send![self.as_obj(), protectionOptions]
        })
    }

    fn replace_region(
        &self,
        region: MtlRegion,
        level: u64,
        slice: u64,
        pixel_bytes: HostRange<'_>,
        bytes_per_row: u64,
        bytes_per_image: u64,
    ) -> RaiseResult<()> {
        send_return(
            "replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:",
            || unsafe {
                let _: () = msg_send![
                    self.as_obj(),
                    replaceRegion: to_mtl_region(region),
                    mipmapLevel: level,
                    slice: slice,
                    withBytes: pixel_bytes.ptr().as_ptr::<c_void>().cast_const(),
                    bytesPerRow: bytes_per_row,
                    bytesPerImage: bytes_per_image
                ];
            },
        )
    }

    fn resource_index(&self) -> u64 {
        get_resource_index(self.as_obj())
    }

    fn sample_count(&self) -> u64 {
        send_get("sampleCount", || unsafe {
            msg_send![self.as_obj(), sampleCount]
        })
    }

    fn texture_type(&self) -> u64 {
        send_get("textureType", || unsafe {
            msg_send![self.as_obj(), textureType]
        })
    }

    fn unique_identifier(&self) -> u64 {
        get_unique_identifier(self.as_obj())
    }

    fn usage(&self) -> u64 {
        send_get("usage", || unsafe { msg_send![self.as_obj(), usage] })
    }

    fn width(&self) -> u64 {
        send_get("width", || unsafe { msg_send![self.as_obj(), width] })
    }
}

impl Heap<MetalPlatform> for MetalHeap {
    fn gpu_address(&self) -> u64 {
        if !responds(self.as_obj(), sel!(gpuAddress)) {
            return 0;
        }
        send_get("gpuAddress", || unsafe {
            msg_send![self.as_obj(), gpuAddress]
        })
    }

    fn new_buffer_of_length(
        &self,
        length: u64,
        options: u64,
        offset: u64,
    ) -> RaiseResult<Option<MetalBuffer>> {
        let b: Option<Retained<AnyObject>> =
            send_return("newBufferWithLength:options:offset:", || unsafe {
                msg_send![
                    self.as_obj(),
                    newBufferWithLength: length,
                    options: options,
                    offset: offset
                ]
            })?;
        Ok(b.map(|o| MetalBuffer::new_from_heap(o, self.device.clone_ref(), self.heap_guard.clone())))
    }

    fn new_texture(
        &self,
        descriptor: &MetalTextureDescriptor,
        offset: u64,
    ) -> RaiseResult<Option<MetalTexture>> {
        let t: Option<Retained<AnyObject>> =
            send_return("newTextureWithDescriptor:offset:", || unsafe {
                msg_send![
                    self.as_obj(),
                    newTextureWithDescriptor: descriptor.as_obj(),
                    offset: offset
                ]
            })?;
        Ok(t.map(|o| MetalTexture::new_from_heap(o, self.device.clone_ref(), self.heap_guard.clone())))
    }

    fn resource_options(&self) -> u64 {
        resource_options_of(self.as_obj())
    }

    fn set_purgeable_state(&self, state: u64) -> RaiseResult<u64> {
        set_purgeable_state_of(self.as_obj(), state)
    }

    fn storage_mode(&self) -> u64 {
        storage_mode_of(self.as_obj())
    }
}

impl SamplerState for MetalSamplerState {
    fn gpu_resource_id(&self) -> u64 {
        get_gpu_resource_id(self.as_obj())
    }

    fn resource_index(&self) -> u64 {
        get_resource_index(self.as_obj())
    }
}

impl DepthStencilState for MetalDepthStencilState {
    fn gpu_resource_id(&self) -> RaiseResult<u64> {
        send_return("gpuResourceID", || {
            let id: crate::objc_util::RawResourceId =
                unsafe { msg_send![self.as_obj(), gpuResourceID] };
            id.0
        })
    }

    fn resource_index(&self) -> RaiseResult<u64> {
        send_return("resourceIndex", || unsafe {
            msg_send![self.as_obj(), resourceIndex]
        })
    }
}

impl ComputePipeline<MetalPlatform> for MetalComputePipeline {
    fn gpu_resource_id(&self) -> u64 {
        get_gpu_resource_id(self.as_obj())
    }

    fn function_handle(&self, function: &MetalFunction) -> RaiseResult<Option<MetalFunctionHandle>> {
        let h: Option<Retained<AnyObject>> =
            send_return("functionHandleWithFunction:", || {
                autoreleasepool(|_| unsafe {
                    msg_send![self.as_obj(), functionHandleWithFunction: function.as_obj()]
                })
            })?;
        Ok(h.map(MetalFunctionHandle::from_retained))
    }

    fn new_visible_function_table(
        &self,
        function_count: u64,
    ) -> RaiseResult<Option<MetalVisibleFunctionTable>> {
        let cls = get_class(c"MTLVisibleFunctionTableDescriptor")
            .unwrap_or_else(|| unreachable_class("MTLVisibleFunctionTableDescriptor"));
        let tbl: Option<Retained<AnyObject>> =
            send_return("newVisibleFunctionTableWithDescriptor:", || {
                autoreleasepool(|_| {
                    let desc: Retained<AnyObject> = unsafe { msg_send![cls, new] };
                    unsafe {
                        let _: () = msg_send![&*desc, setFunctionCount: function_count];
                        msg_send![self.as_obj(), newVisibleFunctionTableWithDescriptor: &*desc]
                    }
                })
            })?;
        Ok(tbl.map(MetalVisibleFunctionTable::from_retained))
    }

    fn imageblock_memory_length(&self, imageblock_dimensions: MtlSize) -> RaiseResult<u64> {
        send_return("imageblockMemoryLengthForDimensions:", || unsafe {
            msg_send![
                self.as_obj(),
                imageblockMemoryLengthForDimensions: to_mtl_size(imageblock_dimensions)
            ]
        })
    }

    fn max_total_threads_per_threadgroup(&self) -> u64 {
        send_get("maxTotalThreadsPerThreadgroup", || unsafe {
            msg_send![self.as_obj(), maxTotalThreadsPerThreadgroup]
        })
    }

    fn resource_index(&self) -> u64 {
        get_resource_index(self.as_obj())
    }

    fn static_threadgroup_memory_length(&self) -> u64 {
        send_get("staticThreadgroupMemoryLength", || unsafe {
            msg_send![self.as_obj(), staticThreadgroupMemoryLength]
        })
    }

    fn support_indirect_command_buffers(&self) -> bool {
        send_get("supportIndirectCommandBuffers", || {
            let b: Bool = unsafe { msg_send![self.as_obj(), supportIndirectCommandBuffers] };
            b.as_bool()
        })
    }

    fn thread_execution_width(&self) -> u64 {
        send_get("threadExecutionWidth", || unsafe {
            msg_send![self.as_obj(), threadExecutionWidth]
        })
    }

    fn unique_identifier(&self) -> u64 {
        get_unique_identifier(self.as_obj())
    }

    fn finish(&self) -> Result<(), String> {
        // Native Metal pipelines are compiled synchronously at create time.
        Ok(())
    }
}

impl RenderPipeline for MetalRenderPipeline {
    fn gpu_resource_id(&self) -> u64 {
        get_gpu_resource_id(self.as_obj())
    }

    fn imageblock_memory_length(&self, imageblock_dimensions: MtlSize) -> RaiseResult<u64> {
        send_return("imageblockMemoryLengthForDimensions:", || unsafe {
            msg_send![
                self.as_obj(),
                imageblockMemoryLengthForDimensions: to_mtl_size(imageblock_dimensions)
            ]
        })
    }

    fn imageblock_sample_length(&self) -> u64 {
        send_get("imageblockSampleLength", || unsafe {
            msg_send![self.as_obj(), imageblockSampleLength]
        })
    }

    fn max_total_threads_per_threadgroup(&self) -> u64 {
        send_get("maxTotalThreadsPerThreadgroup", || unsafe {
            msg_send![self.as_obj(), maxTotalThreadsPerThreadgroup]
        })
    }

    fn max_total_threads_per_object_threadgroup(&self) -> u64 {
        if !responds(self.as_obj(), sel!(maxTotalThreadsPerObjectThreadgroup)) {
            return 0;
        }
        send_get("maxTotalThreadsPerObjectThreadgroup", || unsafe {
            msg_send![self.as_obj(), maxTotalThreadsPerObjectThreadgroup]
        })
    }

    fn max_total_threads_per_mesh_threadgroup(&self) -> u64 {
        if !responds(self.as_obj(), sel!(maxTotalThreadsPerMeshThreadgroup)) {
            return 0;
        }
        send_get("maxTotalThreadsPerMeshThreadgroup", || unsafe {
            msg_send![self.as_obj(), maxTotalThreadsPerMeshThreadgroup]
        })
    }

    fn object_thread_execution_width(&self) -> u64 {
        if !responds(self.as_obj(), sel!(objectThreadExecutionWidth)) {
            return 0;
        }
        send_get("objectThreadExecutionWidth", || unsafe {
            msg_send![self.as_obj(), objectThreadExecutionWidth]
        })
    }

    fn mesh_thread_execution_width(&self) -> u64 {
        if !responds(self.as_obj(), sel!(meshThreadExecutionWidth)) {
            return 0;
        }
        send_get("meshThreadExecutionWidth", || unsafe {
            msg_send![self.as_obj(), meshThreadExecutionWidth]
        })
    }

    fn max_total_threadgroups_per_mesh_grid(&self) -> u64 {
        if !responds(self.as_obj(), sel!(maxTotalThreadgroupsPerMeshGrid)) {
            return 0;
        }
        send_get("maxTotalThreadgroupsPerMeshGrid", || unsafe {
            msg_send![self.as_obj(), maxTotalThreadgroupsPerMeshGrid]
        })
    }

    fn resource_index(&self) -> u64 {
        get_resource_index(self.as_obj())
    }

    fn support_indirect_command_buffers(&self) -> bool {
        send_get("supportIndirectCommandBuffers", || {
            let b: Bool = unsafe { msg_send![self.as_obj(), supportIndirectCommandBuffers] };
            b.as_bool()
        })
    }

    fn threadgroup_size_matches_tile_size(&self) -> bool {
        send_get("threadgroupSizeMatchesTileSize", || {
            let b: Bool = unsafe { msg_send![self.as_obj(), threadgroupSizeMatchesTileSize] };
            b.as_bool()
        })
    }

    fn unique_identifier(&self) -> u64 {
        get_unique_identifier(self.as_obj())
    }

    fn finish(&self) -> Result<(), String> {
        Ok(())
    }
}

/// Builds an `MTLFunctionConstantValues` from a slice of [`FunctionConstant`].
fn build_function_constants(constants: &[FunctionConstant]) -> Retained<AnyObject> {
    let cls = get_class(c"MTLFunctionConstantValues")
        .unwrap_or_else(|| unreachable_class("MTLFunctionConstantValues"));
    let cv: Retained<AnyObject> = send_get("new", || unsafe { msg_send![cls, new] });
    for c in constants {
        if let Some(bytes) = c.bytes() {
            send_get("setConstantValue:type:atIndex:", || unsafe {
                let _: () = msg_send![
                    &*cv,
                    setConstantValue: bytes.as_ptr().cast::<c_void>(),
                    type: u64::from(c.data_type),
                    atIndex: u64::from(c.index)
                ];
            });
        }
    }
    cv
}

impl Library<MetalPlatform> for MetalLibrary {
    fn function_names(&self) -> Vec<String> {
        autoreleasepool(|_| {
            let arr: Option<Retained<AnyObject>> = send_get("functionNames", || unsafe {
                msg_send![self.as_obj(), functionNames]
            });
            let Some(arr) = arr else {
                return Vec::new();
            };
            let count: u64 = send_get("count", || unsafe { msg_send![&*arr, count] });
            let mut out = Vec::with_capacity(count as usize);
            for i in 0..count {
                let item: *mut AnyObject = send_get("objectAtIndex:", || unsafe {
                    msg_send![&*arr, objectAtIndex: i]
                });
                if let Some(s) = unsafe { ns_string_to_rust(item) } {
                    out.push(s);
                }
            }
            out
        })
    }

    fn new_function(&self, on: OnFault, function_name: &str) -> RaiseResult<Option<MetalFunction>> {
        autoreleasepool(|_| {
            let name = ns_string(function_name);
            let f: Option<Retained<AnyObject>> = send_raise("newFunctionWithName:", on, || unsafe {
                msg_send![self.as_obj(), newFunctionWithName: &*name]
            })?;
            Ok(f.map(MetalFunction::from_retained))
        })
    }

    fn new_function_with_constants(
        &self,
        on: OnFault,
        function_name: &str,
        constants: &[FunctionConstant],
    ) -> RaiseResult<Option<MetalFunction>> {
        autoreleasepool(|_| {
            let name = ns_string(function_name);
            let cv = build_function_constants(constants);
            let mut err: *mut AnyObject = std::ptr::null_mut();
            let f: Option<Retained<AnyObject>> =
                send_raise("newFunctionWithName:constantValues:error:", on, || unsafe {
                    msg_send![
                        self.as_obj(),
                        newFunctionWithName: &*name,
                        constantValues: &*cv,
                        error: &mut err
                    ]
                })?;
            Ok(f.map(MetalFunction::from_retained))
        })
    }

    fn new_function_with_options(
        &self,
        on: OnFault,
        function_name: &str,
        constants: &[FunctionConstant],
        options: u64,
        specialized_name: Option<&str>,
    ) -> RaiseResult<Option<MetalFunction>> {
        let cls = get_class(c"MTLFunctionDescriptor")
            .unwrap_or_else(|| unreachable_class("MTLFunctionDescriptor"));
        autoreleasepool(|_| {
            let fd: Retained<AnyObject> = send_get("functionDescriptor", || unsafe {
                msg_send![cls, functionDescriptor]
            });
            let name = ns_string(function_name);
            send_get("setName:", || unsafe {
                let _: () = msg_send![&*fd, setName: &*name];
            });
            if let Some(spec) = specialized_name {
                let s = ns_string(spec);
                send_get("setSpecializedName:", || unsafe {
                    let _: () = msg_send![&*fd, setSpecializedName: &*s];
                });
            }
            if !constants.is_empty() {
                let cv = build_function_constants(constants);
                send_get("setConstantValues:", || unsafe {
                    let _: () = msg_send![&*fd, setConstantValues: &*cv];
                });
            }
            send_get("setOptions:", || unsafe {
                let _: () = msg_send![&*fd, setOptions: options];
            });
            let mut err: *mut AnyObject = std::ptr::null_mut();
            let f: Option<Retained<AnyObject>> =
                send_raise("newFunctionWithDescriptor:error:", on, || unsafe {
                    msg_send![
                        self.as_obj(),
                        newFunctionWithDescriptor: &*fd,
                        error: &mut err
                    ]
                })?;
            Ok(f.map(MetalFunction::from_retained))
        })
    }
}
