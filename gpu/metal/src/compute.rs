//! `MTLComputeCommandEncoder` wrapper.

#![allow(unsafe_code)]

use objc2::runtime::{AnyObject, Bool};
use objc2::{msg_send, sel};

use reims_vgpu_vulkan::core::platform::Encoded;
use reims_vgpu_vulkan::core::platform::compute::{ComputeCmd, ComputeEncoder};
use reims_vgpu_vulkan::core::raise::{OnFault, RaiseResult};

use crate::MetalPlatform;
use crate::blit::resource_ref_ptr;
use crate::objc_util::{
    define_mtl_handle, responds, send_raise, send_return, to_mtl_region, to_mtl_size, to_ns_range,
};
use crate::resource::{MetalBuffer, MetalFence};

define_mtl_handle! {
    /// Wrapper around `id<MTLComputeCommandEncoder>`.
    pub struct MetalComputeEncoder;
}

impl ComputeEncoder<MetalPlatform> for MetalComputeEncoder {
    fn encode(&self, on: OnFault, cmd: ComputeCmd<'_, MetalPlatform>) -> RaiseResult<Encoded> {
        let o = self.as_obj();
        let sel_name = cmd.selector();
        match cmd {
            ComputeCmd::DispatchThreadgroups {
                threadgroups_per_grid,
                threads_per_threadgroup,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        dispatchThreadgroups: to_mtl_size(threadgroups_per_grid),
                        threadsPerThreadgroup: to_mtl_size(threads_per_threadgroup)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::DispatchThreadgroupsIndirect {
                indirect_buffer,
                indirect_buffer_offset,
                threads_per_threadgroup,
            } => {
                let ib = indirect_buffer.map_or(std::ptr::null_mut(), |b| b.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        dispatchThreadgroupsWithIndirectBuffer: ib,
                        indirectBufferOffset: indirect_buffer_offset,
                        threadsPerThreadgroup: to_mtl_size(threads_per_threadgroup)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::DispatchThreads {
                threads_per_grid,
                threads_per_threadgroup,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        dispatchThreads: to_mtl_size(threads_per_grid),
                        threadsPerThreadgroup: to_mtl_size(threads_per_threadgroup)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::DispatchThreadsIndirect {
                indirect_buffer,
                indirect_buffer_offset,
            } => {
                if !responds(
                    o,
                    sel!(dispatchThreadsWithIndirectBuffer:indirectBufferOffset:),
                ) {
                    return Ok(Encoded::REFUSED);
                }
                let ib = indirect_buffer.map_or(std::ptr::null_mut(), |b| b.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        dispatchThreadsWithIndirectBuffer: ib,
                        indirectBufferOffset: indirect_buffer_offset
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::EncodeStartDoWhile => {
                if !responds(o, sel!(encodeStartDoWhile)) {
                    return Ok(Encoded::REFUSED);
                }
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, encodeStartDoWhile];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::EncodeStartElse => {
                if !responds(o, sel!(encodeStartElse)) {
                    return Ok(Encoded::REFUSED);
                }
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, encodeStartElse];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::EncodeStartIf {
                buffer,
                offset,
                comparison,
                reference_value,
            } => {
                if !responds(o, sel!(encodeStartIf:offset:comparison:referenceValue:)) {
                    return Ok(Encoded::REFUSED);
                }
                let b = buffer.map_or(std::ptr::null_mut(), |b| b.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        encodeStartIf: b,
                        offset: offset,
                        comparison: comparison,
                        referenceValue: reference_value
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::EncodeStartWhile {
                buffer,
                offset,
                comparison,
                reference_value,
            } => {
                if !responds(o, sel!(encodeStartWhile:offset:comparison:referenceValue:)) {
                    return Ok(Encoded::REFUSED);
                }
                let b = buffer.map_or(std::ptr::null_mut(), |b| b.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        encodeStartWhile: b,
                        offset: offset,
                        comparison: comparison,
                        referenceValue: reference_value
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::EndEncoding => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, endEncoding];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::ExecuteCommandsIndirect {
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
            ComputeCmd::ExecuteCommandsInBuffer {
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
            ComputeCmd::CompressedTextureReinterpretationFlush => {
                if responds(o, sel!(insertCompressedTextureReinterpretationFlush)) {
                    send_raise(sel_name, on, || unsafe {
                        let _: () = msg_send![o, insertCompressedTextureReinterpretationFlush];
                    })?;
                }
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::MemoryBarrierWithResources { resources } => {
                let ptrs: Vec<*const AnyObject> =
                    resources.iter().copied().map(resource_ref_ptr).collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        memoryBarrierWithResources: ptrs.as_ptr(),
                        count: ptrs.len()
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::MemoryBarrierWithScope { scope } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, memoryBarrierWithScope: scope];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::SetBufferOffset { offset, index } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setBufferOffset: offset, atIndex: index];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::SetBufferOffsetAttributeStride {
                offset,
                stride,
                index,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setBufferOffset: offset,
                        attributeStride: stride,
                        atIndex: index
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::SetBuffersAttributeStrides {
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
                        setBuffers: ptrs.as_ptr(),
                        offsets: offsets.as_ptr(),
                        attributeStrides: strides.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::SetBuffers {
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
                        setBuffers: ptrs.as_ptr(),
                        offsets: offsets.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::SetComputePipelineState { state } => {
                let p = state.map_or(std::ptr::null_mut(), |s| s.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setComputePipelineState: p];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::SetImageblockWidth { width, height } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setImageblockWidth: width, height: height];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::SetSamplerStatesLodClamps {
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
                        setSamplerStates: ptrs.as_ptr(),
                        lodMinClamps: lod_min_clamps.as_ptr(),
                        lodMaxClamps: lod_max_clamps.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::SetSamplerStates { samplers, range } => {
                let ptrs: Vec<*const AnyObject> = samplers
                    .iter()
                    .map(|s| s.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setSamplerStates: ptrs.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::SetStageInRegion { region } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setStageInRegion: to_mtl_region(region)];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::SetStageInRegionIndirect {
                indirect_buffer,
                indirect_buffer_offset,
            } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setStageInRegionWithIndirectBuffer: indirect_buffer.as_obj(),
                        indirectBufferOffset: indirect_buffer_offset
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::SetTexture { texture, index } => {
                let t = texture.map_or(std::ptr::null_mut(), |x| x.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setTexture: t, atIndex: index];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::SetTextures { textures, range } => {
                let ptrs: Vec<*const AnyObject> = textures
                    .iter()
                    .map(|t| t.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setTextures: ptrs.as_ptr(),
                        withRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::SetThreadgroupMemoryLength { length, index } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, setThreadgroupMemoryLength: length, atIndex: index];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::SetVisibleFunctionTable {
                function_table,
                buffer_index,
            } => {
                let ft = function_table.map_or(std::ptr::null_mut(), |x| x.as_ptr());
                send_raise(sel_name, on, || unsafe {
                    let _: () =
                        msg_send![o, setVisibleFunctionTable: ft, atBufferIndex: buffer_index];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::SetVisibleFunctionTables {
                function_tables,
                range,
            } => {
                let ptrs: Vec<*const AnyObject> = function_tables
                    .iter()
                    .map(|t| t.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![
                        o,
                        setVisibleFunctionTables: ptrs.as_ptr(),
                        withBufferRange: to_ns_range(range)
                    ];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::UpdateFence { fence } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, updateFence: fence.as_obj()];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::UseHeaps { heaps } => {
                let ptrs: Vec<*const AnyObject> = heaps
                    .iter()
                    .map(|h| h.map_or(std::ptr::null(), |x| x.as_ptr().cast_const()))
                    .collect();
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, useHeaps: ptrs.as_ptr(), count: ptrs.len()];
                })?;
                Ok(Encoded::RECORDED)
            }
            ComputeCmd::UseResources { resources, usage } => {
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
            ComputeCmd::WaitForFence { fence } => {
                send_raise(sel_name, on, || unsafe {
                    let _: () = msg_send![o, waitForFence: fence.as_obj()];
                })?;
                Ok(Encoded::RECORDED)
            }
        }
    }

    fn update_fence(&self, on: OnFault, fence: &MetalFence) -> RaiseResult<Encoded> {
        self.encode(on, ComputeCmd::UpdateFence { fence })
    }

    fn encode_end_do_while(
        &self,
        buffer: Option<&MetalBuffer>,
        offset: u64,
        comparison: u64,
        reference_value: u32,
    ) -> RaiseResult<bool> {
        if !responds(
            self.as_obj(),
            sel!(encodeEndDoWhile:offset:comparison:referenceValue:),
        ) {
            return Ok(false);
        }
        let b = buffer.map_or(std::ptr::null_mut(), |x| x.as_ptr());
        send_return("encodeEndDoWhile:offset:comparison:referenceValue:", || {
            let r: Bool = unsafe {
                msg_send![
                    self.as_obj(),
                    encodeEndDoWhile: b,
                    offset: offset,
                    comparison: comparison,
                    referenceValue: reference_value
                ]
            };
            r.as_bool()
        })
    }

    fn encode_end_if(&self) -> RaiseResult<bool> {
        if !responds(self.as_obj(), sel!(encodeEndIf)) {
            return Ok(false);
        }
        send_return("encodeEndIf", || {
            let r: Bool = unsafe { msg_send![self.as_obj(), encodeEndIf] };
            r.as_bool()
        })
    }

    fn encode_end_while(&self) -> RaiseResult<bool> {
        if !responds(self.as_obj(), sel!(encodeEndWhile)) {
            return Ok(false);
        }
        send_return("encodeEndWhile", || {
            let r: Bool = unsafe { msg_send![self.as_obj(), encodeEndWhile] };
            r.as_bool()
        })
    }
}
