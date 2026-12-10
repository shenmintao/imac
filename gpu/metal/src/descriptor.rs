//! `MTLTextureDescriptor` and `MTLRenderPassDescriptor` wrappers.

#![allow(unsafe_code)]

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyObject, Bool};
use objc2::{msg_send, sel};

use reims_vgpu_vulkan::core::platform::descriptor::{RenderPassDescriptor, TextureDescriptor};
use reims_vgpu_vulkan::core::platform::types::MtlSamplePosition;
use reims_vgpu_vulkan::core::platform::values::{
    AttachmentState, ColorAttachmentSet, DepthAttachmentSet, PassSet, StencilAttachmentSet,
    TextureDesc,
};
use reims_vgpu_vulkan::core::raise::{OnFault, RaiseResult};

use crate::MetalPlatform;
use crate::objc_util::{
    define_mtl_handle, get_class, responds, send_get, send_raise, send_return, to_clear_color,
    to_sample_pos, to_swizzle, unreachable_class,
};

define_mtl_handle! {
    /// Wrapper around `MTLTextureDescriptor`.
    pub struct MetalTextureDescriptor;
    /// Wrapper around `MTLRenderPassDescriptor`.
    pub struct MetalRenderPassDescriptor;
}

impl MetalTextureDescriptor {
    /// Builds an `MTLTextureDescriptor` from a [`TextureDesc`] value, sending setters in spec order.
    pub(crate) fn from_desc(desc: &TextureDesc) -> Self {
        let cls = get_class(c"MTLTextureDescriptor")
            .unwrap_or_else(|| unreachable_class("MTLTextureDescriptor"));
        let obj: Retained<AnyObject> = send_get("new", || {
            // SAFETY: `+[MTLTextureDescriptor new]` returns a +1 descriptor.
            unsafe { msg_send![cls, new] }
        });
        let td = Self::from_retained(obj);
        let o = td.as_obj();

        send_get("setTextureType:", || unsafe {
            let _: () = msg_send![o, setTextureType: desc.texture_type];
        });
        if let Some(fb) = desc.framebuffer_only
            && responds(o, sel!(setFramebufferOnly:))
        {
            send_get("setFramebufferOnly:", || unsafe {
                let _: () = msg_send![o, setFramebufferOnly: Bool::new(fb)];
            });
        }
        if let Some(dr) = desc.is_drawable
            && responds(o, sel!(setIsDrawable:))
        {
            send_get("setIsDrawable:", || unsafe {
                let _: () = msg_send![o, setIsDrawable: Bool::new(dr)];
            });
        }
        if let Some(opt) = desc.allow_gpu_optimized_contents {
            send_get("setAllowGPUOptimizedContents:", || unsafe {
                let _: () = msg_send![o, setAllowGPUOptimizedContents: Bool::new(opt)];
            });
        }
        send_get("setWidth:", || unsafe {
            let _: () = msg_send![o, setWidth: desc.width];
        });
        send_get("setHeight:", || unsafe {
            let _: () = msg_send![o, setHeight: desc.height];
        });
        send_get("setDepth:", || unsafe {
            let _: () = msg_send![o, setDepth: desc.depth];
        });
        send_get("setMipmapLevelCount:", || unsafe {
            let _: () = msg_send![o, setMipmapLevelCount: desc.mipmap_level_count];
        });
        send_get("setSampleCount:", || unsafe {
            let _: () = msg_send![o, setSampleCount: desc.sample_count];
        });
        send_get("setArrayLength:", || unsafe {
            let _: () = msg_send![o, setArrayLength: desc.array_length];
        });
        send_get("setUsage:", || unsafe {
            let _: () = msg_send![o, setUsage: desc.usage];
        });
        send_get("setPixelFormat:", || unsafe {
            let _: () = msg_send![o, setPixelFormat: desc.pixel_format];
        });
        if let Some(ro) = desc.resource_options {
            send_get("setResourceOptions:", || unsafe {
                let _: () = msg_send![o, setResourceOptions: ro];
            });
        }
        if let Some(prot) = desc.protection_options
            && responds(o, sel!(setProtectionOptions:))
        {
            send_get("setProtectionOptions:", || unsafe {
                let _: () = msg_send![o, setProtectionOptions: prot];
            });
        }
        if let Some(ws) = desc.write_swizzle_enabled
            && responds(o, sel!(setWriteSwizzleEnabled:))
        {
            send_get("setWriteSwizzleEnabled:", || unsafe {
                let _: () = msg_send![o, setWriteSwizzleEnabled: Bool::new(ws)];
            });
        }
        if let Some(sw) = desc.swizzle {
            let mtl_sw = to_swizzle(sw);
            send_get("setSwizzle:", || unsafe {
                let _: () = msg_send![o, setSwizzle: mtl_sw];
            });
        }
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
        if let Some(rot) = desc.rotation
            && responds(o, sel!(setRotation:))
        {
            send_get("setRotation:", || unsafe {
                let _: () = msg_send![o, setRotation: rot];
            });
        }
        td
    }

    /// `+[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:width:height:mipmapped:]`.
    pub(crate) fn texture_2d(
        on: OnFault,
        pixel_format: u64,
        width: u64,
        height: u64,
        mipmapped: bool,
    ) -> RaiseResult<Self> {
        let cls = get_class(c"MTLTextureDescriptor")
            .unwrap_or_else(|| unreachable_class("MTLTextureDescriptor"));
        let obj: Retained<AnyObject> = send_raise(
            "texture2DDescriptorWithPixelFormat:width:height:mipmapped:",
            on,
            || {
                autoreleasepool(|_| unsafe {
                    msg_send![
                        cls,
                        texture2DDescriptorWithPixelFormat: pixel_format,
                        width: width,
                        height: height,
                        mipmapped: Bool::new(mipmapped)
                    ]
                })
            },
        )?;
        Ok(Self::from_retained(obj))
    }

    /// Clones this descriptor (`-[MTLTextureDescriptor copy]`).
    pub(crate) fn copy_descriptor(&self) -> Self {
        let obj: Retained<AnyObject> = send_get("copy", || unsafe {
            msg_send![self.as_obj(), copy]
        });
        Self::from_retained(obj)
    }

    /// Reads `width`.
    pub(crate) fn width(&self) -> u64 {
        send_get("width", || unsafe { msg_send![self.as_obj(), width] })
    }

    /// Reads `height`.
    pub(crate) fn height(&self) -> u64 {
        send_get("height", || unsafe { msg_send![self.as_obj(), height] })
    }

    /// Reads `mipmapLevelCount`.
    pub(crate) fn mipmap_level_count(&self) -> u64 {
        send_get("mipmapLevelCount", || unsafe {
            msg_send![self.as_obj(), mipmapLevelCount]
        })
    }

    /// Reads `resourceOptions`.
    pub(crate) fn resource_options(&self) -> u64 {
        send_get("resourceOptions", || unsafe {
            msg_send![self.as_obj(), resourceOptions]
        })
    }
}

impl TextureDescriptor<MetalPlatform> for MetalTextureDescriptor {
    fn set_resource_options(&self, resource_options: u64) {
        send_get("setResourceOptions:", || unsafe {
            let _: () = msg_send![self.as_obj(), setResourceOptions: resource_options];
        });
    }

    fn set_rotation(&self, rotation: u64) {
        if responds(self.as_obj(), sel!(setRotation:)) {
            send_get("setRotation:", || unsafe {
                let _: () = msg_send![self.as_obj(), setRotation: rotation];
            });
        }
    }

    fn set_usage(&self, usage: u64) {
        send_get("setUsage:", || unsafe {
            let _: () = msg_send![self.as_obj(), setUsage: usage];
        });
    }

    fn set_width(&self, width: u64) {
        send_get("setWidth:", || unsafe {
            let _: () = msg_send![self.as_obj(), setWidth: width];
        });
    }

    fn set_height(&self, height: u64) {
        send_get("setHeight:", || unsafe {
            let _: () = msg_send![self.as_obj(), setHeight: height];
        });
    }

    fn set_depth(&self, depth: u64) {
        send_get("setDepth:", || unsafe {
            let _: () = msg_send![self.as_obj(), setDepth: depth];
        });
    }

    fn set_texture_type(&self, texture_type: u64) {
        send_get("setTextureType:", || unsafe {
            let _: () = msg_send![self.as_obj(), setTextureType: texture_type];
        });
    }

    fn set_pixel_format(&self, pixel_format: u64) {
        send_get("setPixelFormat:", || unsafe {
            let _: () = msg_send![self.as_obj(), setPixelFormat: pixel_format];
        });
    }

    fn rotation(&self) -> u64 {
        if !responds(self.as_obj(), sel!(rotation)) {
            return 0;
        }
        send_get("rotation", || unsafe { msg_send![self.as_obj(), rotation] })
    }

    fn storage_mode(&self) -> u64 {
        send_get("storageMode", || unsafe {
            msg_send![self.as_obj(), storageMode]
        })
    }

    fn pixel_format(&self) -> u64 {
        send_get("pixelFormat", || unsafe {
            msg_send![self.as_obj(), pixelFormat]
        })
    }

    fn texture_type(&self) -> u64 {
        send_get("textureType", || unsafe {
            msg_send![self.as_obj(), textureType]
        })
    }
}

impl MetalRenderPassDescriptor {
    /// `[MTLRenderPassDescriptor new]`.
    pub(crate) fn new_owned() -> Self {
        let cls = get_class(c"MTLRenderPassDescriptor")
            .unwrap_or_else(|| unreachable_class("MTLRenderPassDescriptor"));
        let obj: Retained<AnyObject> = send_get("new", || unsafe { msg_send![cls, new] });
        Self::from_retained(obj)
    }

    /// `[MTLRenderPassDescriptor renderPassDescriptor]`.
    pub(crate) fn new_autoreleased() -> Self {
        let cls = get_class(c"MTLRenderPassDescriptor")
            .unwrap_or_else(|| unreachable_class("MTLRenderPassDescriptor"));
        let obj: Retained<AnyObject> = send_get("renderPassDescriptor", || {
            autoreleasepool(|_| unsafe { msg_send![cls, renderPassDescriptor] })
        });
        Self::from_retained(obj)
    }
}

/// Applies common attachment properties shared by color, depth, and stencil attachments.
#[allow(clippy::too_many_arguments)]
fn apply_common_attachment(
    att: &AnyObject,
    texture: Option<Option<&crate::resource::MetalTexture>>,
    resolve_texture: Option<Option<&crate::resource::MetalTexture>>,
    level: Option<u64>,
    slice: Option<u64>,
    depth_plane: Option<u64>,
    resolve_level: Option<u64>,
    resolve_slice: Option<u64>,
    resolve_depth_plane: Option<u64>,
    load_action: Option<u64>,
    store_action: Option<u64>,
    store_action_options: Option<u64>,
) {
    if let Some(tex) = texture {
        let ptr = tex.map_or(std::ptr::null_mut(), |t| t.as_ptr());
        send_get("setTexture:", || unsafe {
            let _: () = msg_send![att, setTexture: ptr];
        });
    }
    if let Some(tex) = resolve_texture {
        let ptr = tex.map_or(std::ptr::null_mut(), |t| t.as_ptr());
        send_get("setResolveTexture:", || unsafe {
            let _: () = msg_send![att, setResolveTexture: ptr];
        });
    }
    if let Some(v) = level {
        send_get("setLevel:", || unsafe {
            let _: () = msg_send![att, setLevel: v];
        });
    }
    if let Some(v) = slice {
        send_get("setSlice:", || unsafe {
            let _: () = msg_send![att, setSlice: v];
        });
    }
    if let Some(v) = depth_plane {
        send_get("setDepthPlane:", || unsafe {
            let _: () = msg_send![att, setDepthPlane: v];
        });
    }
    if let Some(v) = resolve_level {
        send_get("setResolveLevel:", || unsafe {
            let _: () = msg_send![att, setResolveLevel: v];
        });
    }
    if let Some(v) = resolve_slice {
        send_get("setResolveSlice:", || unsafe {
            let _: () = msg_send![att, setResolveSlice: v];
        });
    }
    if let Some(v) = resolve_depth_plane {
        send_get("setResolveDepthPlane:", || unsafe {
            let _: () = msg_send![att, setResolveDepthPlane: v];
        });
    }
    if let Some(v) = load_action {
        send_get("setLoadAction:", || unsafe {
            let _: () = msg_send![att, setLoadAction: v];
        });
    }
    if let Some(v) = store_action {
        send_get("setStoreAction:", || unsafe {
            let _: () = msg_send![att, setStoreAction: v];
        });
    }
    if let Some(v) = store_action_options {
        send_get("setStoreActionOptions:", || unsafe {
            let _: () = msg_send![att, setStoreActionOptions: v];
        });
    }
}

fn read_attachment_state(att: Option<&AnyObject>) -> AttachmentState {
    let Some(att) = att else {
        return AttachmentState::default();
    };
    let load_action: u64 = send_get("loadAction", || unsafe { msg_send![att, loadAction] });
    let store_action: u64 = send_get("storeAction", || unsafe { msg_send![att, storeAction] });
    AttachmentState {
        load_action,
        store_action,
    }
}

impl RenderPassDescriptor<MetalPlatform> for MetalRenderPassDescriptor {
    fn set_sample_positions(&self, positions: &[MtlSamplePosition]) -> RaiseResult<()> {
        let converted: Vec<_> = positions.iter().copied().map(to_sample_pos).collect();
        let ptr = if converted.is_empty() {
            std::ptr::null()
        } else {
            converted.as_ptr()
        };
        send_return("setSamplePositions:count:", || unsafe {
            let _: () = msg_send![
                self.as_obj(),
                setSamplePositions: ptr,
                count: converted.len()
            ];
        })
    }

    fn set_pass(&self, set: &PassSet<'_, MetalPlatform>) {
        let o = self.as_obj();
        if let Some(buf) = set.visibility_result_buffer {
            let ptr = buf.map_or(std::ptr::null_mut(), |b| b.as_ptr());
            send_get("setVisibilityResultBuffer:", || unsafe {
                let _: () = msg_send![o, setVisibilityResultBuffer: ptr];
            });
        }
        if let Some(v) = set.visibility_result_type
            && responds(o, sel!(setVisibilityResultType:))
        {
            send_get("setVisibilityResultType:", || unsafe {
                let _: () = msg_send![o, setVisibilityResultType: v as i64];
            });
        }
        if let Some(v) = set.render_target_array_length {
            send_get("setRenderTargetArrayLength:", || unsafe {
                let _: () = msg_send![o, setRenderTargetArrayLength: v];
            });
        }
        if let Some(v) = set.render_target_width {
            send_get("setRenderTargetWidth:", || unsafe {
                let _: () = msg_send![o, setRenderTargetWidth: v];
            });
        }
        if let Some(v) = set.render_target_height {
            send_get("setRenderTargetHeight:", || unsafe {
                let _: () = msg_send![o, setRenderTargetHeight: v];
            });
        }
        if let Some(v) = set.default_raster_sample_count {
            send_get("setDefaultRasterSampleCount:", || unsafe {
                let _: () = msg_send![o, setDefaultRasterSampleCount: v];
            });
        }
        if let Some(v) = set.default_color_sample_count
            && responds(o, sel!(setDefaultColorSampleCount:))
        {
            send_get("setDefaultColorSampleCount:", || unsafe {
                let _: () = msg_send![o, setDefaultColorSampleCount: v];
            });
        }
        if let Some(rm) = set.rasterization_rate_map {
            let ptr = rm.map_or(std::ptr::null_mut(), |r| r.as_ptr());
            send_get("setRasterizationRateMap:", || unsafe {
                let _: () = msg_send![o, setRasterizationRateMap: ptr];
            });
        }
        if let Some(v) = set.imageblock_sample_length {
            send_get("setImageblockSampleLength:", || unsafe {
                let _: () = msg_send![o, setImageblockSampleLength: v];
            });
        }
        if let Some(v) = set.threadgroup_memory_length {
            send_get("setThreadgroupMemoryLength:", || unsafe {
                let _: () = msg_send![o, setThreadgroupMemoryLength: v];
            });
        }
        if let Some(v) = set.tile_width {
            send_get("setTileWidth:", || unsafe {
                let _: () = msg_send![o, setTileWidth: v];
            });
        }
        if let Some(v) = set.tile_height {
            send_get("setTileHeight:", || unsafe {
                let _: () = msg_send![o, setTileHeight: v];
            });
        }
    }

    fn set_color_attachment(
        &self,
        on: OnFault,
        index: u64,
        set: &ColorAttachmentSet<'_, MetalPlatform>,
    ) -> RaiseResult<()> {
        autoreleasepool(|_| {
            let colors: Option<Retained<AnyObject>> = send_get("colorAttachments", || unsafe {
                msg_send![self.as_obj(), colorAttachments]
            });
            let Some(colors) = colors else {
                return Ok(());
            };
            let att: Option<Retained<AnyObject>> =
                send_raise("objectAtIndexedSubscript:", on, || unsafe {
                    msg_send![&*colors, objectAtIndexedSubscript: index]
                })?;
            let Some(att) = att else {
                return Ok(());
            };
            apply_common_attachment(
                &att,
                set.texture,
                set.resolve_texture,
                set.level,
                set.slice,
                set.depth_plane,
                set.resolve_level,
                set.resolve_slice,
                set.resolve_depth_plane,
                set.load_action,
                set.store_action,
                set.store_action_options,
            );
            if let Some(cc) = set.clear_color {
                let mtl_cc = to_clear_color(cc);
                send_get("setClearColor:", || unsafe {
                    let _: () = msg_send![&*att, setClearColor: mtl_cc];
                });
            }
            Ok(())
        })
    }

    fn set_depth_attachment(&self, set: &DepthAttachmentSet<'_, MetalPlatform>) {
        autoreleasepool(|_| {
            let att: Option<Retained<AnyObject>> = send_get("depthAttachment", || unsafe {
                msg_send![self.as_obj(), depthAttachment]
            });
            let Some(att) = att else {
                return;
            };
            apply_common_attachment(
                &att,
                set.texture,
                set.resolve_texture,
                set.level,
                set.slice,
                set.depth_plane,
                set.resolve_level,
                set.resolve_slice,
                set.resolve_depth_plane,
                set.load_action,
                set.store_action,
                set.store_action_options,
            );
            if let Some(d) = set.clear_depth {
                send_get("setClearDepth:", || unsafe {
                    let _: () = msg_send![&*att, setClearDepth: d];
                });
            }
            if let Some(f) = set.depth_resolve_filter {
                send_get("setDepthResolveFilter:", || unsafe {
                    let _: () = msg_send![&*att, setDepthResolveFilter: f];
                });
            }
        });
    }

    fn set_stencil_attachment(&self, set: &StencilAttachmentSet<'_, MetalPlatform>) {
        autoreleasepool(|_| {
            let att: Option<Retained<AnyObject>> = send_get("stencilAttachment", || unsafe {
                msg_send![self.as_obj(), stencilAttachment]
            });
            let Some(att) = att else {
                return;
            };
            apply_common_attachment(
                &att,
                set.texture,
                set.resolve_texture,
                set.level,
                set.slice,
                set.depth_plane,
                set.resolve_level,
                set.resolve_slice,
                set.resolve_depth_plane,
                set.load_action,
                set.store_action,
                set.store_action_options,
            );
            if let Some(s) = set.clear_stencil {
                send_get("setClearStencil:", || unsafe {
                    let _: () = msg_send![&*att, setClearStencil: s];
                });
            }
            if let Some(f) = set.stencil_resolve_filter {
                send_get("setStencilResolveFilter:", || unsafe {
                    let _: () = msg_send![&*att, setStencilResolveFilter: f];
                });
            }
        });
    }

    fn color_attachment_state(&self, index: u64) -> RaiseResult<AttachmentState> {
        autoreleasepool(|_| {
            let colors: Option<Retained<AnyObject>> = send_get("colorAttachments", || unsafe {
                msg_send![self.as_obj(), colorAttachments]
            });
            let Some(colors) = colors else {
                return Ok(AttachmentState::default());
            };
            let att: Option<Retained<AnyObject>> =
                send_return("objectAtIndexedSubscript:", || unsafe {
                    msg_send![&*colors, objectAtIndexedSubscript: index]
                })?;
            Ok(read_attachment_state(att.as_deref()))
        })
    }

    fn depth_attachment_state(&self) -> AttachmentState {
        autoreleasepool(|_| {
            let att: Option<Retained<AnyObject>> = send_get("depthAttachment", || unsafe {
                msg_send![self.as_obj(), depthAttachment]
            });
            read_attachment_state(att.as_deref())
        })
    }

    fn stencil_attachment_state(&self) -> AttachmentState {
        autoreleasepool(|_| {
            let att: Option<Retained<AnyObject>> = send_get("stencilAttachment", || unsafe {
                msg_send![self.as_obj(), stencilAttachment]
            });
            read_attachment_state(att.as_deref())
        })
    }
}
