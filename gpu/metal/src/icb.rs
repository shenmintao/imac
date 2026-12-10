//! `MTLIndirectCommandBuffer`, `MTLIndirectRenderCommand`, and `MTLIndirectComputeCommand`.

#![allow(unsafe_code)]

use std::marker::PhantomData;

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyObject, Bool};
use objc2::{msg_send, sel};
use objc2_metal::MTLRegion;

use reims_vgpu_vulkan::core::platform::icb::{
    DispatchThreadgroupsArgs, DispatchThreadsArgs, DrawArgs, DrawIndexedArgs,
    DrawIndexedPatchesArgs, DrawPatchesArgs, IcbComputeCmd, IcbRenderCmd, ImageBlockArgs,
    IndirectCommandBuffer, IndirectComputeCommand, IndirectRenderCommand, TessellationFactorArgs,
};
use reims_vgpu_vulkan::core::platform::types::{MtlRegion, NsRange};
use reims_vgpu_vulkan::core::raise::RaiseResult;

use crate::MetalPlatform;
use crate::objc_util::{
    ObjHandle, define_mtl_handle, from_mtl_region, from_mtl_size, get_gpu_resource_id,
    get_resource_index, get_unique_identifier, responds, send_get, send_return, to_mtl_region,
    to_mtl_size, to_ns_range,
};

define_mtl_handle! {
    /// Wrapper around `id<MTLIndirectCommandBuffer>`.
    pub struct MetalIcb;
}

/// Lent `id<MTLIndirectRenderCommand>`.
#[derive(Debug)]
pub struct MetalIndirectRenderCommand<'a> {
    obj: ObjHandle,
    _borrow: PhantomData<&'a MetalIcb>,
}

/// Lent `id<MTLIndirectComputeCommand>`.
#[derive(Debug)]
pub struct MetalIndirectComputeCommand<'a> {
    obj: ObjHandle,
    _borrow: PhantomData<&'a MetalIcb>,
}

impl IndirectCommandBuffer<MetalPlatform> for MetalIcb {
    fn gpu_resource_id(&self) -> u64 {
        get_gpu_resource_id(self.as_obj())
    }

    fn compute_command(
        &self,
        command_index: u64,
    ) -> RaiseResult<Option<MetalIndirectComputeCommand<'_>>> {
        let obj: Option<Retained<AnyObject>> =
            send_return("indirectComputeCommandAtIndex:", || {
                autoreleasepool(|_| unsafe {
                    msg_send![self.as_obj(), indirectComputeCommandAtIndex: command_index]
                })
            })?;
        Ok(obj.map(|o| MetalIndirectComputeCommand {
            obj: ObjHandle::from_retained(o),
            _borrow: PhantomData,
        }))
    }

    fn render_command(
        &self,
        command_index: u64,
    ) -> RaiseResult<Option<MetalIndirectRenderCommand<'_>>> {
        let obj: Option<Retained<AnyObject>> =
            send_return("indirectRenderCommandAtIndex:", || {
                autoreleasepool(|_| unsafe {
                    msg_send![self.as_obj(), indirectRenderCommandAtIndex: command_index]
                })
            })?;
        Ok(obj.map(|o| MetalIndirectRenderCommand {
            obj: ObjHandle::from_retained(o),
            _borrow: PhantomData,
        }))
    }

    fn reset_with_range(&self, location: u64, length: u64) -> RaiseResult<()> {
        let range = to_ns_range(NsRange::new(location, length));
        send_return("resetWithRange:", || unsafe {
            let _: () = msg_send![self.as_obj(), resetWithRange: range];
        })
    }

    fn resource_index(&self) -> u64 {
        get_resource_index(self.as_obj())
    }

    fn size(&self) -> u64 {
        send_get("size", || unsafe { msg_send![self.as_obj(), size] })
    }

    fn unique_identifier(&self) -> u64 {
        get_unique_identifier(self.as_obj())
    }
}

impl IndirectRenderCommand<MetalPlatform> for MetalIndirectRenderCommand<'_> {
    fn encode(&self, cmd: IcbRenderCmd<'_, MetalPlatform>) -> RaiseResult<()> {
        let o = self.obj.as_obj();
        let sel_name = cmd.selector();
        match cmd {
            IcbRenderCmd::ClearBarrier => send_return(sel_name, || unsafe {
                let _: () = msg_send![o, clearBarrier];
            }),
            IcbRenderCmd::DrawIndexedPatches {
                number_of_patch_control_points,
                patch_start,
                patch_count,
                patch_index_buffer,
                patch_index_buffer_offset,
                control_point_index_buffer,
                control_point_index_buffer_offset,
                instance_count,
                base_instance,
                buffer,
                offset,
                instance_stride,
            } => send_return(sel_name, || unsafe {
                let pib = patch_index_buffer.map_or(std::ptr::null_mut(), |b| b.as_ptr());
                let cpib = control_point_index_buffer.map_or(std::ptr::null_mut(), |b| b.as_ptr());
                let tfb = buffer.map_or(std::ptr::null_mut(), |b| b.as_ptr());
                let _: () = msg_send![
                    o,
                    drawIndexedPatches: number_of_patch_control_points,
                    patchStart: patch_start,
                    patchCount: patch_count,
                    patchIndexBuffer: pib,
                    patchIndexBufferOffset: patch_index_buffer_offset,
                    controlPointIndexBuffer: cpib,
                    controlPointIndexBufferOffset: control_point_index_buffer_offset,
                    instanceCount: instance_count,
                    baseInstance: base_instance,
                    tessellationFactorBuffer: tfb,
                    tessellationFactorBufferOffset: offset,
                    tessellationFactorBufferInstanceStride: instance_stride
                ];
            }),
            IcbRenderCmd::DrawIndexedPrimitives {
                primitive_type,
                index_count,
                index_type,
                index_buffer,
                index_buffer_offset,
                instance_count,
                base_vertex,
                base_instance,
            } => send_return(sel_name, || unsafe {
                let ib = index_buffer.map_or(std::ptr::null_mut(), |b| b.as_ptr());
                let _: () = msg_send![
                    o,
                    drawIndexedPrimitives: primitive_type,
                    indexCount: index_count,
                    indexType: index_type,
                    indexBuffer: ib,
                    indexBufferOffset: index_buffer_offset,
                    instanceCount: instance_count,
                    baseVertex: base_vertex,
                    baseInstance: base_instance
                ];
            }),
            IcbRenderCmd::DrawPatches {
                number_of_patch_control_points,
                patch_start,
                patch_count,
                patch_index_buffer,
                patch_index_buffer_offset,
                instance_count,
                base_instance,
                buffer,
                offset,
                instance_stride,
            } => send_return(sel_name, || unsafe {
                let pib = patch_index_buffer.map_or(std::ptr::null_mut(), |b| b.as_ptr());
                let tfb = buffer.map_or(std::ptr::null_mut(), |b| b.as_ptr());
                let _: () = msg_send![
                    o,
                    drawPatches: number_of_patch_control_points,
                    patchStart: patch_start,
                    patchCount: patch_count,
                    patchIndexBuffer: pib,
                    patchIndexBufferOffset: patch_index_buffer_offset,
                    instanceCount: instance_count,
                    baseInstance: base_instance,
                    tessellationFactorBuffer: tfb,
                    tessellationFactorBufferOffset: offset,
                    tessellationFactorBufferInstanceStride: instance_stride
                ];
            }),
            IcbRenderCmd::DrawPrimitives {
                primitive_type,
                vertex_start,
                vertex_count,
                instance_count,
                base_instance,
            } => send_return(sel_name, || unsafe {
                let _: () = msg_send![
                    o,
                    drawPrimitives: primitive_type,
                    vertexStart: vertex_start,
                    vertexCount: vertex_count,
                    instanceCount: instance_count,
                    baseInstance: base_instance
                ];
            }),
            IcbRenderCmd::Reset => send_return(sel_name, || unsafe {
                let _: () = msg_send![o, reset];
            }),
            IcbRenderCmd::SetBarrier => send_return(sel_name, || unsafe {
                let _: () = msg_send![o, setBarrier];
            }),
            IcbRenderCmd::SetFragmentBuffer {
                buffer,
                offset,
                index,
            } => send_return(sel_name, || unsafe {
                let b = buffer.map_or(std::ptr::null_mut(), |b| b.as_ptr());
                let _: () = msg_send![o, setFragmentBuffer: b, offset: offset, atIndex: index];
            }),
            IcbRenderCmd::SetRenderPipelineState { pipeline_state } => {
                send_return(sel_name, || unsafe {
                    let p = pipeline_state.map_or(std::ptr::null_mut(), |p| p.as_ptr());
                    let _: () = msg_send![o, setRenderPipelineState: p];
                })
            }
            IcbRenderCmd::SetVertexBuffer {
                buffer,
                offset,
                index,
            } => send_return(sel_name, || unsafe {
                let b = buffer.map_or(std::ptr::null_mut(), |b| b.as_ptr());
                let _: () = msg_send![o, setVertexBuffer: b, offset: offset, atIndex: index];
            }),
            IcbRenderCmd::SetVertexBufferAttributeStride {
                buffer,
                offset,
                stride,
                index,
            } => send_return(sel_name, || unsafe {
                let b = buffer.map_or(std::ptr::null_mut(), |b| b.as_ptr());
                let _: () = msg_send![
                    o,
                    setVertexBuffer: b,
                    offset: offset,
                    attributeStride: stride,
                    atIndex: index
                ];
            }),
        }
    }

    fn command_type(&self) -> u64 {
        send_get("getCommandType", || unsafe {
            msg_send![self.obj.as_obj(), getCommandType]
        })
    }

    fn fragment_buffer_address(&self, index: u64) -> RaiseResult<u64> {
        send_return("getFragmentBufferAddressAtIndex:", || unsafe {
            msg_send![self.obj.as_obj(), getFragmentBufferAddressAtIndex: index]
        })
    }

    fn pipeline_state_unique_identifier(&self) -> u64 {
        send_get("getPipelineStateUniqueIdentifier", || unsafe {
            msg_send![self.obj.as_obj(), getPipelineStateUniqueIdentifier]
        })
    }

    fn vertex_attribute_stride(&self, index: u64) -> RaiseResult<u64> {
        send_return("getVertexAttributeStrideAtIndex:", || unsafe {
            msg_send![self.obj.as_obj(), getVertexAttributeStrideAtIndex: index]
        })
    }

    fn vertex_buffer_address(&self, index: u64) -> RaiseResult<u64> {
        send_return("getVertexBufferAddressAtIndex:", || unsafe {
            msg_send![self.obj.as_obj(), getVertexBufferAddressAtIndex: index]
        })
    }

    fn has_barrier(&self) -> bool {
        if !responds(self.obj.as_obj(), sel!(hasBarrier)) {
            return false;
        }
        send_get("hasBarrier", || {
            let b: Bool = unsafe { msg_send![self.obj.as_obj(), hasBarrier] };
            b.as_bool()
        })
    }

    fn draw_args(&self) -> Option<DrawArgs> {
        autoreleasepool(|_| {
            let a: Option<Retained<AnyObject>> = send_get("drawArguments", || unsafe {
                msg_send![self.obj.as_obj(), drawArguments]
            });
            let a = a?;
            Some(DrawArgs {
                primitive_type: send_get("primitiveType", || unsafe {
                    msg_send![&*a, primitiveType]
                }),
                vertex_start: send_get("vertexStart", || unsafe { msg_send![&*a, vertexStart] }),
                vertex_count: send_get("vertexCount", || unsafe { msg_send![&*a, vertexCount] }),
                instance_count: send_get("instanceCount", || unsafe {
                    msg_send![&*a, instanceCount]
                }),
                base_instance: send_get("baseInstance", || unsafe {
                    msg_send![&*a, baseInstance]
                }),
            })
        })
    }

    fn draw_indexed_args(&self) -> Option<DrawIndexedArgs> {
        autoreleasepool(|_| {
            let a: Option<Retained<AnyObject>> = send_get("drawIndexedArguments", || unsafe {
                msg_send![self.obj.as_obj(), drawIndexedArguments]
            });
            let a = a?;
            Some(DrawIndexedArgs {
                index_buffer_gpu_virtual_address: send_get(
                    "indexBufferGPUVirtualAddress",
                    || unsafe { msg_send![&*a, indexBufferGPUVirtualAddress] },
                ),
                primitive_type: send_get("primitiveType", || unsafe {
                    msg_send![&*a, primitiveType]
                }),
                index_type: send_get("indexType", || unsafe { msg_send![&*a, indexType] }),
                index_count: send_get("indexCount", || unsafe { msg_send![&*a, indexCount] }),
                instance_count: send_get("instanceCount", || unsafe {
                    msg_send![&*a, instanceCount]
                }),
                base_vertex: send_get("baseVertex", || unsafe { msg_send![&*a, baseVertex] }),
                base_instance: send_get("baseInstance", || unsafe {
                    msg_send![&*a, baseInstance]
                }),
            })
        })
    }

    fn draw_patches_args(&self) -> Option<DrawPatchesArgs> {
        autoreleasepool(|_| {
            let a: Option<Retained<AnyObject>> = send_get("drawPatchesArguments", || unsafe {
                msg_send![self.obj.as_obj(), drawPatchesArguments]
            });
            let a = a?;
            Some(DrawPatchesArgs {
                patch_index_buffer_gpu_virtual_address: send_get(
                    "patchIndexBufferGPUVirtualAddress",
                    || unsafe { msg_send![&*a, patchIndexBufferGPUVirtualAddress] },
                ),
                number_of_patch_control_points: send_get(
                    "numberOfPatchControlPoints",
                    || unsafe { msg_send![&*a, numberOfPatchControlPoints] },
                ),
                patch_start: send_get("patchStart", || unsafe { msg_send![&*a, patchStart] }),
                patch_count: send_get("patchCount", || unsafe { msg_send![&*a, patchCount] }),
                instance_count: send_get("instanceCount", || unsafe {
                    msg_send![&*a, instanceCount]
                }),
                base_instance: send_get("baseInstance", || unsafe {
                    msg_send![&*a, baseInstance]
                }),
            })
        })
    }

    fn draw_indexed_patches_args(&self) -> Option<DrawIndexedPatchesArgs> {
        autoreleasepool(|_| {
            let a: Option<Retained<AnyObject>> =
                send_get("drawIndexedPatchesArguments", || unsafe {
                    msg_send![self.obj.as_obj(), drawIndexedPatchesArguments]
                });
            let a = a?;
            Some(DrawIndexedPatchesArgs {
                patch_index_buffer_gpu_virtual_address: send_get(
                    "patchIndexBufferGPUVirtualAddress",
                    || unsafe { msg_send![&*a, patchIndexBufferGPUVirtualAddress] },
                ),
                control_point_index_buffer_gpu_virtual_address: send_get(
                    "controlPointIndexBufferGPUVirtualAddress",
                    || unsafe { msg_send![&*a, controlPointIndexBufferGPUVirtualAddress] },
                ),
                number_of_patch_control_points: send_get(
                    "numberOfPatchControlPoints",
                    || unsafe { msg_send![&*a, numberOfPatchControlPoints] },
                ),
                patch_start: send_get("patchStart", || unsafe { msg_send![&*a, patchStart] }),
                patch_count: send_get("patchCount", || unsafe { msg_send![&*a, patchCount] }),
                instance_count: send_get("instanceCount", || unsafe {
                    msg_send![&*a, instanceCount]
                }),
                base_instance: send_get("baseInstance", || unsafe {
                    msg_send![&*a, baseInstance]
                }),
            })
        })
    }

    fn tessellation_factor_args(&self) -> Option<TessellationFactorArgs> {
        autoreleasepool(|_| {
            let a: Option<Retained<AnyObject>> =
                send_get("getTessellationFactorArguments", || unsafe {
                    msg_send![self.obj.as_obj(), getTessellationFactorArguments]
                });
            let a = a?;
            Some(TessellationFactorArgs {
                gpu_virtual_address: send_get("GPUVirtualAddress", || unsafe {
                    msg_send![&*a, GPUVirtualAddress]
                }),
                instance_stride: send_get("instanceStride", || unsafe {
                    msg_send![&*a, instanceStride]
                }),
                scale: send_get("scale", || unsafe { msg_send![&*a, scale] }),
            })
        })
    }
}

impl IndirectComputeCommand<MetalPlatform> for MetalIndirectComputeCommand<'_> {
    fn encode(&self, cmd: IcbComputeCmd<'_, MetalPlatform>) -> RaiseResult<()> {
        let o = self.obj.as_obj();
        let sel_name = cmd.selector();
        match cmd {
            IcbComputeCmd::ClearBarrier => send_return(sel_name, || unsafe {
                let _: () = msg_send![o, clearBarrier];
            }),
            IcbComputeCmd::ConcurrentDispatchThreadgroups {
                threadgroups_per_grid,
                threads_per_threadgroup,
            } => send_return(sel_name, || unsafe {
                let _: () = msg_send![
                    o,
                    concurrentDispatchThreadgroups: to_mtl_size(threadgroups_per_grid),
                    threadsPerThreadgroup: to_mtl_size(threads_per_threadgroup)
                ];
            }),
            IcbComputeCmd::ConcurrentDispatchThreads {
                threads_per_grid,
                threads_per_threadgroup,
            } => send_return(sel_name, || unsafe {
                let _: () = msg_send![
                    o,
                    concurrentDispatchThreads: to_mtl_size(threads_per_grid),
                    threadsPerThreadgroup: to_mtl_size(threads_per_threadgroup)
                ];
            }),
            IcbComputeCmd::Reset => send_return(sel_name, || unsafe {
                let _: () = msg_send![o, reset];
            }),
            IcbComputeCmd::SetBarrier => send_return(sel_name, || unsafe {
                let _: () = msg_send![o, setBarrier];
            }),
            IcbComputeCmd::SetComputePipelineState { pipeline_state } => {
                send_return(sel_name, || unsafe {
                    let p = pipeline_state.map_or(std::ptr::null_mut(), |p| p.as_ptr());
                    let _: () = msg_send![o, setComputePipelineState: p];
                })
            }
            IcbComputeCmd::SetImageblockWidth { width, height } => {
                send_return(sel_name, || unsafe {
                    let _: () = msg_send![o, setImageblockWidth: width, height: height];
                })
            }
            IcbComputeCmd::SetKernelBuffer {
                buffer,
                offset,
                index,
            } => send_return(sel_name, || unsafe {
                let b = buffer.map_or(std::ptr::null_mut(), |b| b.as_ptr());
                let _: () = msg_send![o, setKernelBuffer: b, offset: offset, atIndex: index];
            }),
            IcbComputeCmd::SetKernelBufferAttributeStride {
                buffer,
                offset,
                stride,
                index,
            } => send_return(sel_name, || unsafe {
                let b = buffer.map_or(std::ptr::null_mut(), |b| b.as_ptr());
                let _: () = msg_send![
                    o,
                    setKernelBuffer: b,
                    offset: offset,
                    attributeStride: stride,
                    atIndex: index
                ];
            }),
            IcbComputeCmd::SetStageInRegion { region } => send_return(sel_name, || unsafe {
                let _: () = msg_send![o, setStageInRegion: to_mtl_region(region)];
            }),
            IcbComputeCmd::SetThreadgroupMemoryLength { length, index } => {
                send_return(sel_name, || unsafe {
                    let _: () = msg_send![o, setThreadgroupMemoryLength: length, atIndex: index];
                })
            }
        }
    }

    fn command_type(&self) -> u64 {
        send_get("getCommandType", || unsafe {
            msg_send![self.obj.as_obj(), getCommandType]
        })
    }

    fn kernel_attribute_stride(&self, index: u64) -> RaiseResult<u64> {
        send_return("getKernelAttributeStrideAtIndex:", || unsafe {
            msg_send![self.obj.as_obj(), getKernelAttributeStrideAtIndex: index]
        })
    }

    fn kernel_buffer_address(&self, index: u64) -> RaiseResult<u64> {
        send_return("getKernelBufferAddressAtIndex:", || unsafe {
            msg_send![self.obj.as_obj(), getKernelBufferAddressAtIndex: index]
        })
    }

    fn pipeline_state_unique_identifier(&self) -> u64 {
        send_get("getPipelineStateUniqueIdentifier", || unsafe {
            msg_send![self.obj.as_obj(), getPipelineStateUniqueIdentifier]
        })
    }

    fn stage_in_region(&self) -> MtlRegion {
        let r: MTLRegion = send_get("getStageInRegion", || unsafe {
            msg_send![self.obj.as_obj(), getStageInRegion]
        });
        from_mtl_region(r)
    }

    fn threadgroup_memory_length(&self, index: u64) -> RaiseResult<u64> {
        send_return("getThreadgroupMemoryLengthAtIndex:", || unsafe {
            msg_send![self.obj.as_obj(), getThreadgroupMemoryLengthAtIndex: index]
        })
    }

    fn has_barrier(&self) -> bool {
        if !responds(self.obj.as_obj(), sel!(hasBarrier)) {
            return false;
        }
        send_get("hasBarrier", || {
            let b: Bool = unsafe { msg_send![self.obj.as_obj(), hasBarrier] };
            b.as_bool()
        })
    }

    fn dispatch_threadgroups_args(&self) -> Option<DispatchThreadgroupsArgs> {
        autoreleasepool(|_| {
            let a: Option<Retained<AnyObject>> =
                send_get("dispatchThreadgroupsArguments", || unsafe {
                    msg_send![self.obj.as_obj(), dispatchThreadgroupsArguments]
                });
            let a = a?;
            Some(DispatchThreadgroupsArgs {
                threadgroups_per_grid: from_mtl_size(send_get("threadgroupsPerGrid", || unsafe {
                    msg_send![&*a, threadgroupsPerGrid]
                })),
                threads_per_threadgroup: from_mtl_size(send_get(
                    "threadsPerThreadgroup",
                    || unsafe { msg_send![&*a, threadsPerThreadgroup] },
                )),
            })
        })
    }

    fn dispatch_threads_args(&self) -> Option<DispatchThreadsArgs> {
        autoreleasepool(|_| {
            let a: Option<Retained<AnyObject>> =
                send_get("dispatchThreadsArguments", || unsafe {
                    msg_send![self.obj.as_obj(), dispatchThreadsArguments]
                });
            let a = a?;
            Some(DispatchThreadsArgs {
                threads_per_grid: from_mtl_size(send_get("threadsPerGrid", || unsafe {
                    msg_send![&*a, threadsPerGrid]
                })),
                threads_per_threadgroup: from_mtl_size(send_get(
                    "threadsPerThreadgroup",
                    || unsafe { msg_send![&*a, threadsPerThreadgroup] },
                )),
            })
        })
    }

    fn image_block_args(&self) -> Option<ImageBlockArgs> {
        autoreleasepool(|_| {
            let a: Option<Retained<AnyObject>> = send_get("getImageBlockSize", || unsafe {
                msg_send![self.obj.as_obj(), getImageBlockSize]
            });
            let a = a?;
            Some(ImageBlockArgs {
                width: send_get("width", || unsafe { msg_send![&*a, width] }),
                height: send_get("height", || unsafe { msg_send![&*a, height] }),
            })
        })
    }
}
