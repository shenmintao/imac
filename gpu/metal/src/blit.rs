//! `MTLBlitCommandEncoder` wrapper.

#![allow(unsafe_code)]

use std::ffi::c_void;
use std::ops::Range;

use objc2::runtime::AnyObject;
use objc2::{msg_send, sel};

use reims_vgpu_vulkan::core::platform::Encoded;
use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder, ResourceRef};
use reims_vgpu_vulkan::core::raise::{OnFault, RaiseResult};

use crate::MetalPlatform;
use crate::objc_util::{
    define_mtl_handle, responds, send_raise, to_clear_color, to_mtl_origin, to_mtl_region,
    to_mtl_size, to_ns_range,
};
use crate::resource::MetalBuffer;

define_mtl_handle! {
    /// Wrapper around `id<MTLBlitCommandEncoder>`.
    pub struct MetalBlitEncoder;
}

/// Converts an optional [`ResourceRef`] to a raw nullable Objective-C pointer.
#[inline]
pub(crate) fn resource_ref_ptr(res: Option<ResourceRef<'_, MetalPlatform>>) -> *const AnyObject {
    match res {
        None => std::ptr::null(),
        Some(ResourceRef::Buffer(b)) => b.as_ptr().cast_const(),
        Some(ResourceRef::Texture(t)) => t.as_ptr().cast_const(),
        Some(ResourceRef::Icb(i)) => i.as_ptr().cast_const(),
    }
}

impl BlitEncoder<MetalPlatform> for MetalBlitEncoder {
    fn encode(&self, on: OnFault, cmd: BlitCmd<'_, MetalPlatform>) -> RaiseResult<Encoded> {
        let o = self.as_obj();
        let sel_name = cmd.selector();
        match cmd {
            BlitCmd::CopyBufferToTexture {
                source_buffer,
                source_offset,
                source_bytes_per_row,
                source_bytes_per_image,
                source_size,
                destination_texture,
                destination_slice,
                destination_level,
                destination_origin,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        copyFromBuffer: source_buffer.as_obj(),
                        sourceOffset: source_offset,
                        sourceBytesPerRow: source_bytes_per_row,
                        sourceBytesPerImage: source_bytes_per_image,
                        sourceSize: to_mtl_size(source_size),
                        toTexture: destination_texture.as_obj(),
                        destinationSlice: destination_slice,
                        destinationLevel: destination_level,
                        destinationOrigin: to_mtl_origin(destination_origin)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            BlitCmd::CopyBufferToTextureOptions {
                source_buffer,
                source_offset,
                source_bytes_per_row,
                source_bytes_per_image,
                source_size,
                destination_texture,
                destination_slice,
                destination_level,
                destination_origin,
                options,
            } => {
                let sb = source_buffer.map_or(std::ptr::null_mut(), |b| b.as_ptr());
                let dt = destination_texture.map_or(std::ptr::null_mut(), |t| t.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        copyFromBuffer: sb,
                        sourceOffset: source_offset,
                        sourceBytesPerRow: source_bytes_per_row,
                        sourceBytesPerImage: source_bytes_per_image,
                        sourceSize: to_mtl_size(source_size),
                        toTexture: dt,
                        destinationSlice: destination_slice,
                        destinationLevel: destination_level,
                        destinationOrigin: to_mtl_origin(destination_origin),
                        options: options
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            BlitCmd::CopyBufferToBuffer {
                source_buffer,
                source_offset,
                destination_buffer,
                destination_offset,
                size,
            } => {
                let sb = source_buffer.map_or(std::ptr::null_mut(), |b| b.as_ptr());
                let db = destination_buffer.map_or(std::ptr::null_mut(), |b| b.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        copyFromBuffer: sb,
                        sourceOffset: source_offset,
                        toBuffer: db,
                        destinationOffset: destination_offset,
                        size: size
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            BlitCmd::CopyTextureToBuffer {
                source_texture,
                source_slice,
                source_level,
                source_origin,
                source_size,
                destination_buffer,
                destination_offset,
                destination_bytes_per_row,
                destination_bytes_per_image,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        copyFromTexture: source_texture.as_obj(),
                        sourceSlice: source_slice,
                        sourceLevel: source_level,
                        sourceOrigin: to_mtl_origin(source_origin),
                        sourceSize: to_mtl_size(source_size),
                        toBuffer: destination_buffer.as_obj(),
                        destinationOffset: destination_offset,
                        destinationBytesPerRow: destination_bytes_per_row,
                        destinationBytesPerImage: destination_bytes_per_image
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            BlitCmd::CopyTextureToBufferOptions {
                source_texture,
                source_slice,
                source_level,
                source_origin,
                source_size,
                destination_buffer,
                destination_offset,
                destination_bytes_per_row,
                destination_bytes_per_image,
                options,
            } => {
                let st = source_texture.map_or(std::ptr::null_mut(), |t| t.as_ptr());
                let db = destination_buffer.map_or(std::ptr::null_mut(), |b| b.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        copyFromTexture: st,
                        sourceSlice: source_slice,
                        sourceLevel: source_level,
                        sourceOrigin: to_mtl_origin(source_origin),
                        sourceSize: to_mtl_size(source_size),
                        toBuffer: db,
                        destinationOffset: destination_offset,
                        destinationBytesPerRow: destination_bytes_per_row,
                        destinationBytesPerImage: destination_bytes_per_image,
                        options: options
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            BlitCmd::CopyTextureRegion {
                source_texture,
                source_slice,
                source_level,
                source_origin,
                source_size,
                destination_texture,
                destination_slice,
                destination_level,
                destination_origin,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        copyFromTexture: source_texture.as_obj(),
                        sourceSlice: source_slice,
                        sourceLevel: source_level,
                        sourceOrigin: to_mtl_origin(source_origin),
                        sourceSize: to_mtl_size(source_size),
                        toTexture: destination_texture.as_obj(),
                        destinationSlice: destination_slice,
                        destinationLevel: destination_level,
                        destinationOrigin: to_mtl_origin(destination_origin)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            BlitCmd::CopyTextureRegionOptions {
                source_texture,
                source_slice,
                source_level,
                source_origin,
                source_size,
                destination_texture,
                destination_slice,
                destination_level,
                destination_origin,
                options,
            } => {
                if responds(
                    o,
                    sel!(copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:options:),
                ) {
                    send_raise(sel_name, on, || unsafe {
                        let _: () = msg_send![
                            o,
                            copyFromTexture: source_texture.as_obj(),
                            sourceSlice: source_slice,
                            sourceLevel: source_level,
                            sourceOrigin: to_mtl_origin(source_origin),
                            sourceSize: to_mtl_size(source_size),
                            toTexture: destination_texture.as_obj(),
                            destinationSlice: destination_slice,
                            destinationLevel: destination_level,
                            destinationOrigin: to_mtl_origin(destination_origin),
                            options: options
                        ];
                    })?;
                } else {
                    send_raise(sel_name, on, || unsafe {
                        let _: () = msg_send![
                            o,
                            copyFromTexture: source_texture.as_obj(),
                            sourceSlice: source_slice,
                            sourceLevel: source_level,
                            sourceOrigin: to_mtl_origin(source_origin),
                            sourceSize: to_mtl_size(source_size),
                            toTexture: destination_texture.as_obj(),
                            destinationSlice: destination_slice,
                            destinationLevel: destination_level,
                            destinationOrigin: to_mtl_origin(destination_origin)
                        ];
                    })?;
                }
                Ok(Encoded::RECORDED)
            }
            BlitCmd::CopyTextureSlices {
                source_texture,
                source_slice,
                source_level,
                destination_texture,
                destination_slice,
                destination_level,
                slice_count,
                level_count,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        copyFromTexture: source_texture.as_obj(),
                        sourceSlice: source_slice,
                        sourceLevel: source_level,
                        toTexture: destination_texture.as_obj(),
                        destinationSlice: destination_slice,
                        destinationLevel: destination_level,
                        sliceCount: slice_count,
                        levelCount: level_count
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            BlitCmd::CopyIndirectCommandBuffer {
                source,
                source_range,
                destination,
                destination_index,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        copyIndirectCommandBuffer: source.as_obj(),
                        sourceRange: to_ns_range(source_range),
                        destination: destination.as_obj(),
                        destinationIndex: destination_index
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            BlitCmd::EndEncoding => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, endEncoding];
                })?;
                Ok(Encoded::RECORDED)
            }
            BlitCmd::FillBufferPattern4 {
                buffer,
                range,
                pattern,
            } => {
                if responds(o, sel!(fillBuffer:range:pattern4:)) {
                    send_raise(sel_name, on, || unsafe {
                        let _: () = msg_send![
                            o,
                            fillBuffer: buffer.as_obj(),
                            range: to_ns_range(range),
                            pattern4: pattern
                        ];
                    })?;
                    Ok(Encoded::RECORDED)
                } else {
                    Ok(Encoded::REFUSED)
                }
            }
            BlitCmd::FillBuffer {
                buffer,
                range,
                value,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        fillBuffer: buffer.as_obj(),
                        range: to_ns_range(range),
                        value: value
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            BlitCmd::FillTexture {
                texture,
                level,
                slice,
                region,
                bytes,
            } => {
                if responds(o, sel!(fillTexture:level:slice:region:bytes:length:)) {
                    send_raise(sel_name, on, || unsafe {
                        let _: () = msg_send![
                            o,
                            fillTexture: texture.as_obj(),
                            level: level,
                            slice: slice,
                            region: to_mtl_region(region),
                            bytes: bytes.ptr().as_ptr::<c_void>().cast_const(),
                            length: bytes.len()
                        ];
                    })?;
                    Ok(Encoded::RECORDED)
                } else {
                    Ok(Encoded::REFUSED)
                }
            }
            BlitCmd::FillTextureColor {
                texture,
                level,
                slice,
                region,
                color,
                pixel_format,
            } => {
                if responds(o, sel!(fillTexture:level:slice:region:color:pixelFormat:)) {
                    send_raise(sel_name, on, || unsafe {
                        let _: () = msg_send![
                            o,
                            fillTexture: texture.as_obj(),
                            level: level,
                            slice: slice,
                            region: to_mtl_region(region),
                            color: to_clear_color(color),
                            pixelFormat: pixel_format
                        ];
                    })?;
                    Ok(Encoded::RECORDED)
                } else {
                    Ok(Encoded::REFUSED)
                }
            }
            BlitCmd::GenerateMipmaps { texture } => {
                let t = texture.map_or(std::ptr::null_mut(), |t| t.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, generateMipmapsForTexture: t];
                })?;
                Ok(Encoded::RECORDED)
            }
            BlitCmd::InvalidateCompressedTexture { texture } => {
                if responds(o, sel!(invalidateCompressedTexture:)) {
                    send_raise(sel_name, on, || unsafe {
                        let _: () = msg_send![o, invalidateCompressedTexture: texture.as_obj()];
                    })?;
                }
                Ok(Encoded::RECORDED)
            }
            BlitCmd::InvalidateCompressedTextureSlice {
                texture,
                slice,
                level,
            } => {
                if responds(o, sel!(invalidateCompressedTexture:slice:level:)) {
                    send_raise(sel_name, on, || unsafe {
                        let _: () = msg_send![
                            o,
                            invalidateCompressedTexture: texture.as_obj(),
                            slice: slice,
                            level: level
                        ];
                    })?;
                }
                Ok(Encoded::RECORDED)
            }
            BlitCmd::OptimizeForCpu { texture } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, optimizeContentsForCPUAccess: texture.as_obj()];
                })?;
                Ok(Encoded::RECORDED)
            }
            BlitCmd::OptimizeForCpuSlice {
                texture,
                slice,
                level,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        optimizeContentsForCPUAccess: texture.as_obj(),
                        slice: slice,
                        level: level
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            BlitCmd::OptimizeForGpu { texture } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, optimizeContentsForGPUAccess: texture.as_obj()];
                })?;
                Ok(Encoded::RECORDED)
            }
            BlitCmd::OptimizeForGpuSlice {
                texture,
                slice,
                level,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        optimizeContentsForGPUAccess: texture.as_obj(),
                        slice: slice,
                        level: level
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            BlitCmd::OptimizeIndirectCommandBuffer {
                indirect_command_buffer,
                range,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        optimizeIndirectCommandBuffer: indirect_command_buffer.as_obj(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            BlitCmd::ResetCommandsInBuffer { buffer, range } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        resetCommandsInBuffer: buffer.as_obj(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            BlitCmd::SynchronizeResource { resource } => {
                let p = resource_ref_ptr(resource);
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, synchronizeResource: p];
                })?;
                Ok(Encoded::RECORDED)
            }
            BlitCmd::SynchronizeTexture {
                texture,
                slice,
                level,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        synchronizeTexture: texture.as_obj(),
                        slice: slice,
                        level: level
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            BlitCmd::UpdateFence { fence } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, updateFence: fence.as_obj()];
                })?;
                Ok(Encoded::RECORDED)
            }
            BlitCmd::WaitForFence { fence } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, waitForFence: fence.as_obj()];
                })?;
                Ok(Encoded::RECORDED)
            }
        }
    }

    fn copy_from_guest_ram(
        &self,
        _on: OnFault,
        _runs: &[Range<u64>],
        _destination: &MetalBuffer,
        _destination_offset: u64,
    ) -> RaiseResult<bool> {
        Ok(false)
    }

    fn copy_from_guest_ram_at(
        &self,
        _on: OnFault,
        _runs: &[(u64, Range<u64>)],
        _destination: &MetalBuffer,
    ) -> RaiseResult<bool> {
        Ok(false)
    }

    fn copy_to_guest_ram(
        &self,
        _on: OnFault,
        _source: &MetalBuffer,
        _runs: &[(u64, Range<u64>)],
    ) -> RaiseResult<bool> {
        Ok(false)
    }
}
