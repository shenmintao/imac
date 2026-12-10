//! `MTLRenderCommandEncoder` wrapper.

#![allow(unsafe_code)]

use objc2::runtime::{AnyObject, Bool};
use objc2::{msg_send, sel};

use reims_vgpu_vulkan::core::platform::Encoded;
use reims_vgpu_vulkan::core::platform::render::{RenderCmd, RenderEncoder};
use reims_vgpu_vulkan::core::raise::{OnFault, RaiseResult};

use crate::MetalPlatform;
use crate::blit::resource_ref_ptr;
use crate::objc_util::{
    define_mtl_handle, responds, send_get, send_raise, to_mtl_region, to_mtl_size, to_ns_range,
    to_scissor, to_view_mapping, to_viewport,
};

define_mtl_handle! {
    /// Wrapper around `id<MTLRenderCommandEncoder>`.
    pub struct MetalRenderEncoder;
}

impl RenderEncoder<MetalPlatform> for MetalRenderEncoder {
    #[allow(clippy::too_many_lines)]
    fn encode(&self, on: OnFault, cmd: RenderCmd<'_, MetalPlatform>) -> RaiseResult<Encoded> {
        let o = self.as_obj();
        let sel_name = cmd.selector();
        match cmd {
            RenderCmd::DispatchThreadsPerTile { threads_per_tile } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () =
                        msg_send![o, dispatchThreadsPerTile: to_mtl_size(threads_per_tile)];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::DispatchThreadsPerTileInRegion {
                threads_per_tile,
                region,
            } => {
                if !responds(o, sel!(dispatchThreadsPerTile:inRegion:)) {
                    return Ok(Encoded::REFUSED);
                }
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        dispatchThreadsPerTile: to_mtl_size(threads_per_tile),
                        inRegion: to_mtl_region(region)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::DispatchThreadsPerTileInRegionIndex {
                threads_per_tile,
                region,
                render_target_array_index,
            } => {
                if !responds(
                    o,
                    sel!(dispatchThreadsPerTile:inRegion:withRenderTargetArrayIndex:),
                ) {
                    return Ok(Encoded::REFUSED);
                }
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        dispatchThreadsPerTile: to_mtl_size(threads_per_tile),
                        inRegion: to_mtl_region(region),
                        withRenderTargetArrayIndex: render_target_array_index
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::DrawIndexedPatchesIndirect {
                number_of_patch_control_points,
                patch_index_buffer,
                patch_index_buffer_offset,
                control_point_index_buffer,
                control_point_index_buffer_offset,
                indirect_buffer,
                indirect_buffer_offset,
            } => {
                let pib = patch_index_buffer.map_or(std::ptr::null_mut(), |b| b.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        drawIndexedPatches: number_of_patch_control_points,
                        patchIndexBuffer: pib,
                        patchIndexBufferOffset: patch_index_buffer_offset,
                        controlPointIndexBuffer: control_point_index_buffer.as_obj(),
                        controlPointIndexBufferOffset: control_point_index_buffer_offset,
                        indirectBuffer: indirect_buffer.as_obj(),
                        indirectBufferOffset: indirect_buffer_offset
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::DrawIndexedPatches {
                number_of_patch_control_points,
                patch_start,
                patch_count,
                patch_index_buffer,
                patch_index_buffer_offset,
                control_point_index_buffer,
                control_point_index_buffer_offset,
                instance_count,
                base_instance,
            } => {
                let pib = patch_index_buffer.map_or(std::ptr::null_mut(), |b| b.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        drawIndexedPatches: number_of_patch_control_points,
                        patchStart: patch_start,
                        patchCount: patch_count,
                        patchIndexBuffer: pib,
                        patchIndexBufferOffset: patch_index_buffer_offset,
                        controlPointIndexBuffer: control_point_index_buffer.as_obj(),
                        controlPointIndexBufferOffset: control_point_index_buffer_offset,
                        instanceCount: instance_count,
                        baseInstance: base_instance
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::DrawIndexedPrimitives {
                primitive_type,
                index_count,
                index_type,
                index_buffer,
                index_buffer_offset,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        drawIndexedPrimitives: primitive_type,
                        indexCount: index_count,
                        indexType: index_type,
                        indexBuffer: index_buffer.as_obj(),
                        indexBufferOffset: index_buffer_offset
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::DrawIndexedPrimitivesInstances {
                primitive_type,
                index_count,
                index_type,
                index_buffer,
                index_buffer_offset,
                instance_count,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        drawIndexedPrimitives: primitive_type,
                        indexCount: index_count,
                        indexType: index_type,
                        indexBuffer: index_buffer.as_obj(),
                        indexBufferOffset: index_buffer_offset,
                        instanceCount: instance_count
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::DrawIndexedPrimitivesBase {
                primitive_type,
                index_count,
                index_type,
                index_buffer,
                index_buffer_offset,
                instance_count,
                base_vertex,
                base_instance,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        drawIndexedPrimitives: primitive_type,
                        indexCount: index_count,
                        indexType: index_type,
                        indexBuffer: index_buffer.as_obj(),
                        indexBufferOffset: index_buffer_offset,
                        instanceCount: instance_count,
                        baseVertex: base_vertex,
                        baseInstance: base_instance
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::DrawIndexedPrimitivesIndirect {
                primitive_type,
                index_type,
                index_buffer,
                index_buffer_offset,
                indirect_buffer,
                indirect_buffer_offset,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        drawIndexedPrimitives: primitive_type,
                        indexType: index_type,
                        indexBuffer: index_buffer.as_obj(),
                        indexBufferOffset: index_buffer_offset,
                        indirectBuffer: indirect_buffer.as_obj(),
                        indirectBufferOffset: indirect_buffer_offset
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::DrawMeshThreadgroups {
                threadgroups_per_grid,
                threads_per_object_threadgroup,
                threads_per_mesh_threadgroup,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        drawMeshThreadgroups: to_mtl_size(threadgroups_per_grid),
                        threadsPerObjectThreadgroup: to_mtl_size(threads_per_object_threadgroup),
                        threadsPerMeshThreadgroup: to_mtl_size(threads_per_mesh_threadgroup)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::DrawMeshThreadgroupsIndirect {
                indirect_buffer,
                indirect_buffer_offset,
                threads_per_object_threadgroup,
                threads_per_mesh_threadgroup,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        drawMeshThreadgroupsWithIndirectBuffer: indirect_buffer.as_obj(),
                        indirectBufferOffset: indirect_buffer_offset,
                        threadsPerObjectThreadgroup: to_mtl_size(threads_per_object_threadgroup),
                        threadsPerMeshThreadgroup: to_mtl_size(threads_per_mesh_threadgroup)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::DrawMeshThreads {
                threads_per_grid,
                threads_per_object_threadgroup,
                threads_per_mesh_threadgroup,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        drawMeshThreads: to_mtl_size(threads_per_grid),
                        threadsPerObjectThreadgroup: to_mtl_size(threads_per_object_threadgroup),
                        threadsPerMeshThreadgroup: to_mtl_size(threads_per_mesh_threadgroup)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::DrawPatchesIndirect {
                number_of_patch_control_points,
                patch_index_buffer,
                patch_index_buffer_offset,
                indirect_buffer,
                indirect_buffer_offset,
            } => {
                let pib = patch_index_buffer.map_or(std::ptr::null_mut(), |b| b.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        drawPatches: number_of_patch_control_points,
                        patchIndexBuffer: pib,
                        patchIndexBufferOffset: patch_index_buffer_offset,
                        indirectBuffer: indirect_buffer.as_obj(),
                        indirectBufferOffset: indirect_buffer_offset
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::DrawPatches {
                number_of_patch_control_points,
                patch_start,
                patch_count,
                patch_index_buffer,
                patch_index_buffer_offset,
                instance_count,
                base_instance,
            } => {
                let pib = patch_index_buffer.map_or(std::ptr::null_mut(), |b| b.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        drawPatches: number_of_patch_control_points,
                        patchStart: patch_start,
                        patchCount: patch_count,
                        patchIndexBuffer: pib,
                        patchIndexBufferOffset: patch_index_buffer_offset,
                        instanceCount: instance_count,
                        baseInstance: base_instance
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::DrawPrimitivesIndirect {
                primitive_type,
                indirect_buffer,
                indirect_buffer_offset,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        drawPrimitives: primitive_type,
                        indirectBuffer: indirect_buffer.as_obj(),
                        indirectBufferOffset: indirect_buffer_offset
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::DrawPrimitives {
                primitive_type,
                vertex_start,
                vertex_count,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        drawPrimitives: primitive_type,
                        vertexStart: vertex_start,
                        vertexCount: vertex_count
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::DrawPrimitivesInstances {
                primitive_type,
                vertex_start,
                vertex_count,
                instance_count,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        drawPrimitives: primitive_type,
                        vertexStart: vertex_start,
                        vertexCount: vertex_count,
                        instanceCount: instance_count
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::DrawPrimitivesBase {
                primitive_type,
                vertex_start,
                vertex_count,
                instance_count,
                base_instance,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        drawPrimitives: primitive_type,
                        vertexStart: vertex_start,
                        vertexCount: vertex_count,
                        instanceCount: instance_count,
                        baseInstance: base_instance
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::EndEncoding => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, endEncoding];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::ExecuteCommandsIndirect {
                indirect_commandbuffer,
                indirect_range_buffer,
                indirect_buffer_offset,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        executeCommandsInBuffer: indirect_commandbuffer.as_obj(),
                        indirectBuffer: indirect_range_buffer.as_obj(),
                        indirectBufferOffset: indirect_buffer_offset
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::ExecuteCommandsInBuffer {
                indirect_command_buffer,
                execution_range,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        executeCommandsInBuffer: indirect_command_buffer.as_obj(),
                        withRange: to_ns_range(execution_range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::MemoryBarrierWithScope {
                scope,
                after,
                before,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        memoryBarrierWithScope: scope,
                        afterStages: after,
                        beforeStages: before
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetAlphaTestReferenceValue { reference_value } => {
                if responds(o, sel!(setAlphaTestReferenceValue:)) {
                    send_raise(sel_name, on, || unsafe {
                        let _: () = msg_send![o, setAlphaTestReferenceValue: reference_value];
                    })?;
                }
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetBlendColorRed {
                red,
                green,
                blue,
                alpha,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setBlendColorRed: red,
                        green: green,
                        blue: blue,
                        alpha: alpha
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetColorResolveTexture {
                texture,
                slice,
                depth_plane,
                level,
                y_invert,
                index,
            } => {
                if !responds(
                    o,
                    sel!(setColorResolveTexture:slice:depthPlane:level:yInvert:atIndex:),
                ) {
                    return Ok(Encoded::REFUSED);
                }
                let t = texture.map_or(std::ptr::null_mut(), |x| x.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setColorResolveTexture: t,
                        slice: slice,
                        depthPlane: depth_plane,
                        level: level,
                        yInvert: Bool::new(y_invert),
                        atIndex: index
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetColorStoreAction {
                store_action,
                color_attachment_index,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setColorStoreAction: store_action,
                        atIndex: color_attachment_index
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetColorStoreActionOptions {
                store_action_options,
                color_attachment_index,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setColorStoreActionOptions: store_action_options,
                        atIndex: color_attachment_index
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetCullMode { cull_mode } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setCullMode: cull_mode];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetDepthBias {
                depth_bias,
                slope_scale,
                clamp,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setDepthBias: depth_bias,
                        slopeScale: slope_scale,
                        clamp: clamp
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetDepthCleared => {
                if responds(o, sel!(setDepthCleared)) {
                    send_raise(sel_name, on, || unsafe {
                        let _: () = msg_send![o, setDepthCleared];
                    })?;
                }
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetDepthClipModeSpi { mode } => {
                if responds(o, sel!(setDepthClipModeSPI:)) {
                    send_raise(sel_name, on, || unsafe {
                        let _: () = msg_send![o, setDepthClipModeSPI: mode];
                    })?;
                } else {
                    send_raise(sel_name, on, || unsafe {
                        let _: () = msg_send![o, setDepthClipMode: mode];
                    })?;
                }
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetDepthResolveTexture {
                texture,
                slice,
                depth_plane,
                level,
                y_invert,
            } => {
                if !responds(
                    o,
                    sel!(setDepthResolveTexture:slice:depthPlane:level:yInvert:),
                ) {
                    return Ok(Encoded::REFUSED);
                }
                let t = texture.map_or(std::ptr::null_mut(), |x| x.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setDepthResolveTexture: t,
                        slice: slice,
                        depthPlane: depth_plane,
                        level: level,
                        yInvert: Bool::new(y_invert)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetDepthStencilState {
                depth_stencil_state,
            } => {
                let d = depth_stencil_state.map_or(std::ptr::null_mut(), |x| x.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setDepthStencilState: d];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetDepthStoreAction { store_action } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setDepthStoreAction: store_action];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetDepthStoreActionOptions {
                store_action_options,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setDepthStoreActionOptions: store_action_options];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetFragmentBuffer {
                buffer,
                offset,
                index,
            } => {
                let b = buffer.map_or(std::ptr::null_mut(), |x| x.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setFragmentBuffer: b, offset: offset, atIndex: index];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetFragmentBufferOffset { offset, index } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setFragmentBufferOffset: offset, atIndex: index];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetFragmentBuffers {
                buffers,
                offsets,
                range,
            } => {
                let ptrs: Vec<*const AnyObject> = buffers
                    .iter()
                    .map(|b| b.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setFragmentBuffers: ptrs.as_ptr(),
                        offsets: offsets.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetFragmentSamplerStatesLodClamps {
                samplers,
                lod_min_clamps,
                lod_max_clamps,
                range,
            } => {
                let ptrs: Vec<*const AnyObject> = samplers
                    .iter()
                    .map(|s| s.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setFragmentSamplerStates: ptrs.as_ptr(),
                        lodMinClamps: lod_min_clamps.as_ptr(),
                        lodMaxClamps: lod_max_clamps.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetFragmentSamplerStates { samplers, range } => {
                let ptrs: Vec<*const AnyObject> = samplers
                    .iter()
                    .map(|s| s.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setFragmentSamplerStates: ptrs.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetFragmentTexture { texture, index } => {
                let t = texture.map_or(std::ptr::null_mut(), |x| x.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setFragmentTexture: t, atIndex: index];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetFragmentTextures { textures, range } => {
                let ptrs: Vec<*const AnyObject> = textures
                    .iter()
                    .map(|t| t.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setFragmentTextures: ptrs.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetFrontFacingWinding {
                front_facing_winding,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setFrontFacingWinding: front_facing_winding];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetLineWidth { line_width } => {
                if responds(o, sel!(setLineWidth:)) {
                    send_raise(sel_name, on, || unsafe {
                        let _: () = msg_send![o, setLineWidth: line_width];
                    })?;
                }
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetMeshBufferOffset { offset, index } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setMeshBufferOffset: offset, atIndex: index];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetMeshBuffers {
                buffers,
                offsets,
                range,
            } => {
                let ptrs: Vec<*const AnyObject> = buffers
                    .iter()
                    .map(|b| b.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setMeshBuffers: ptrs.as_ptr(),
                        offsets: offsets.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetMeshSamplerStatesLodClamps {
                samplers,
                lod_min_clamps,
                lod_max_clamps,
                range,
            } => {
                let ptrs: Vec<*const AnyObject> = samplers
                    .iter()
                    .map(|s| s.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setMeshSamplerStates: ptrs.as_ptr(),
                        lodMinClamps: lod_min_clamps.as_ptr(),
                        lodMaxClamps: lod_max_clamps.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetMeshSamplerStates { samplers, range } => {
                let ptrs: Vec<*const AnyObject> = samplers
                    .iter()
                    .map(|s| s.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setMeshSamplerStates: ptrs.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetMeshTextures { textures, range } => {
                let ptrs: Vec<*const AnyObject> = textures
                    .iter()
                    .map(|t| t.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setMeshTextures: ptrs.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetObjectBufferOffset { offset, index } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setObjectBufferOffset: offset, atIndex: index];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetObjectBuffers {
                buffers,
                offsets,
                range,
            } => {
                let ptrs: Vec<*const AnyObject> = buffers
                    .iter()
                    .map(|b| b.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setObjectBuffers: ptrs.as_ptr(),
                        offsets: offsets.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetObjectSamplerStatesLodClamps {
                samplers,
                lod_min_clamps,
                lod_max_clamps,
                range,
            } => {
                let ptrs: Vec<*const AnyObject> = samplers
                    .iter()
                    .map(|s| s.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setObjectSamplerStates: ptrs.as_ptr(),
                        lodMinClamps: lod_min_clamps.as_ptr(),
                        lodMaxClamps: lod_max_clamps.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetObjectSamplerStates { samplers, range } => {
                let ptrs: Vec<*const AnyObject> = samplers
                    .iter()
                    .map(|s| s.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setObjectSamplerStates: ptrs.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetObjectTextures { textures, range } => {
                let ptrs: Vec<*const AnyObject> = textures
                    .iter()
                    .map(|t| t.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setObjectTextures: ptrs.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetObjectThreadgroupMemoryLength { length, index } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () =
                        msg_send![o, setObjectThreadgroupMemoryLength: length, atIndex: index];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetPointSize { point_size } => {
                if responds(o, sel!(setPointSize:)) {
                    send_raise(sel_name, on, || unsafe {
                        let _: () = msg_send![o, setPointSize: point_size];
                    })?;
                }
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetPrimitiveRestartEnabled { enabled, index } => {
                if responds(o, sel!(setPrimitiveRestartEnabled:index:)) {
                    send_raise(sel_name, on, || unsafe {
                        let _: () = msg_send![
                            o,
                            setPrimitiveRestartEnabled: Bool::new(enabled),
                            index: index
                        ];
                    })?;
                }
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetProvokingVertexMode { mode } => {
                if responds(o, sel!(setProvokingVertexMode:)) {
                    send_raise(sel_name, on, || unsafe {
                        let _: () = msg_send![o, setProvokingVertexMode: mode];
                    })?;
                }
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetRenderPipelineState { pipeline_state } => {
                let p = pipeline_state.map_or(std::ptr::null_mut(), |x| x.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setRenderPipelineState: p];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetScissorRect { rect } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setScissorRect: to_scissor(rect)];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetScissorRects { scissor_rects } => {
                let converted: Vec<_> = scissor_rects.iter().copied().map(to_scissor).collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setScissorRects: converted.as_ptr(),
                        count: converted.len()
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetStencilCleared => {
                if responds(o, sel!(setStencilCleared)) {
                    send_raise(sel_name, on, || unsafe {
                        let _: () = msg_send![o, setStencilCleared];
                    })?;
                }
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetStencilFrontReferenceValue {
                front_reference_value,
                back_reference_value,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setStencilFrontReferenceValue: front_reference_value,
                        backReferenceValue: back_reference_value
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetStencilResolveTexture {
                texture,
                slice,
                depth_plane,
                level,
                y_invert,
            } => {
                if !responds(
                    o,
                    sel!(setStencilResolveTexture:slice:depthPlane:level:yInvert:),
                ) {
                    return Ok(Encoded::REFUSED);
                }
                let t = texture.map_or(std::ptr::null_mut(), |x| x.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setStencilResolveTexture: t,
                        slice: slice,
                        depthPlane: depth_plane,
                        level: level,
                        yInvert: Bool::new(y_invert)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetStencilStoreAction { store_action } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setStencilStoreAction: store_action];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetStencilStoreActionOptions {
                store_action_options,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setStencilStoreActionOptions: store_action_options];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetTessellationFactorBuffer {
                buffer,
                offset,
                instance_stride,
            } => {
                let b = buffer.map_or(std::ptr::null_mut(), |x| x.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setTessellationFactorBuffer: b,
                        offset: offset,
                        instanceStride: instance_stride
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetTessellationFactorScale { scale } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setTessellationFactorScale: scale];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetThreadgroupMemoryLength {
                length,
                offset,
                index,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setThreadgroupMemoryLength: length,
                        offset: offset,
                        atIndex: index
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetTileBufferOffset { offset, index } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setTileBufferOffset: offset, atIndex: index];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetTileBuffers {
                buffers,
                offsets,
                range,
            } => {
                let ptrs: Vec<*const AnyObject> = buffers
                    .iter()
                    .map(|b| b.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setTileBuffers: ptrs.as_ptr(),
                        offsets: offsets.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetTileSamplerStatesLodClamps {
                samplers,
                lod_min_clamps,
                lod_max_clamps,
                range,
            } => {
                let ptrs: Vec<*const AnyObject> = samplers
                    .iter()
                    .map(|s| s.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setTileSamplerStates: ptrs.as_ptr(),
                        lodMinClamps: lod_min_clamps.as_ptr(),
                        lodMaxClamps: lod_max_clamps.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetTileSamplerStates { samplers, range } => {
                let ptrs: Vec<*const AnyObject> = samplers
                    .iter()
                    .map(|s| s.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setTileSamplerStates: ptrs.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetTileTextures { textures, range } => {
                let ptrs: Vec<*const AnyObject> = textures
                    .iter()
                    .map(|t| t.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setTileTextures: ptrs.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetTriangleFillMode { fill_mode } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setTriangleFillMode: fill_mode];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetVertexAmplificationCount { view_mappings } => {
                let converted: Vec<_> = view_mappings.iter().copied().map(to_view_mapping).collect();
                let ptr = if converted.is_empty() {
                    std::ptr::null()
                } else {
                    converted.as_ptr()
                };
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setVertexAmplificationCount: converted.len(),
                        viewMappings: ptr
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetVertexAmplificationMode { mode, value } => {
                if responds(o, sel!(setVertexAmplificationMode:value:)) {
                    send_raise(sel_name, on, || unsafe {
                        let _: () =
                            msg_send![o, setVertexAmplificationMode: mode, value: value];
                    })?;
                }
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetVertexBuffer {
                buffer,
                offset,
                index,
            } => {
                let b = buffer.map_or(std::ptr::null_mut(), |x| x.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setVertexBuffer: b, offset: offset, atIndex: index];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetVertexBufferOffset { offset, index } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setVertexBufferOffset: offset, atIndex: index];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetVertexBufferOffsetAttributeStride {
                offset,
                stride,
                index,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setVertexBufferOffset: offset,
                        attributeStride: stride,
                        atIndex: index
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetVertexBuffersAttributeStrides {
                buffers,
                offsets,
                strides,
                range,
            } => {
                let ptrs: Vec<*const AnyObject> = buffers
                    .iter()
                    .map(|b| b.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setVertexBuffers: ptrs.as_ptr(),
                        offsets: offsets.as_ptr(),
                        attributeStrides: strides.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetVertexBuffers {
                buffers,
                offsets,
                range,
            } => {
                let ptrs: Vec<*const AnyObject> = buffers
                    .iter()
                    .map(|b| b.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setVertexBuffers: ptrs.as_ptr(),
                        offsets: offsets.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetVertexSamplerStatesLodClamps {
                samplers,
                lod_min_clamps,
                lod_max_clamps,
                range,
            } => {
                let ptrs: Vec<*const AnyObject> = samplers
                    .iter()
                    .map(|s| s.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setVertexSamplerStates: ptrs.as_ptr(),
                        lodMinClamps: lod_min_clamps.as_ptr(),
                        lodMaxClamps: lod_max_clamps.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetVertexSamplerStates { samplers, range } => {
                let ptrs: Vec<*const AnyObject> = samplers
                    .iter()
                    .map(|s| s.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setVertexSamplerStates: ptrs.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetVertexTextures { textures, range } => {
                let ptrs: Vec<*const AnyObject> = textures
                    .iter()
                    .map(|t| t.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setVertexTextures: ptrs.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetViewport { viewport } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setViewport: to_viewport(viewport)];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetViewportTransformEnabled { enabled } => {
                if responds(o, sel!(setViewportTransformEnabled:)) {
                    send_raise(sel_name, on, || unsafe {
                        let _: () = msg_send![o, setViewportTransformEnabled: Bool::new(enabled)];
                    })?;
                }
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetViewports { viewports } => {
                let converted: Vec<_> = viewports.iter().copied().map(to_viewport).collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setViewports: converted.as_ptr(),
                        count: converted.len()
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::SetVisibilityResultMode { mode, offset } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setVisibilityResultMode: mode, offset: offset];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::UpdateFence { fence, stages } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, updateFence: fence.as_obj(), afterStages: stages];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::UseHeaps { heaps } => {
                let ptrs: Vec<*const AnyObject> = heaps
                    .iter()
                    .map(|h| h.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, useHeaps: ptrs.as_ptr(), count: ptrs.len()];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::UseHeapsStages { heaps, stages } => {
                let ptrs: Vec<*const AnyObject> = heaps
                    .iter()
                    .map(|h| h.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        useHeaps: ptrs.as_ptr(),
                        count: ptrs.len(),
                        stages: stages
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::UseResources { resources, usage } => {
                let ptrs: Vec<*const AnyObject> =
                    resources.iter().copied().map(resource_ref_ptr).collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        useResources: ptrs.as_ptr(),
                        count: ptrs.len(),
                        usage: usage
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::UseResourcesStages {
                resources,
                usage,
                stages,
            } => {
                let ptrs: Vec<*const AnyObject> =
                    resources.iter().copied().map(resource_ref_ptr).collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        useResources: ptrs.as_ptr(),
                        count: ptrs.len(),
                        usage: usage,
                        stages: stages
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            RenderCmd::WaitForFence { fence, stages } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, waitForFence: fence.as_obj(), beforeStages: stages];
                })?;
                Ok(Encoded::RECORDED)
            }
        }
    }

    fn tile_height(&self) -> u64 {
        send_get("tileHeight", || unsafe {
            msg_send![self.as_obj(), tileHeight]
        })
    }

    fn tile_width(&self) -> u64 {
        send_get("tileWidth", || unsafe {
            msg_send![self.as_obj(), tileWidth]
        })
    }
}
