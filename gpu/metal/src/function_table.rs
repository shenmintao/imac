//! `MTLVisibleFunctionTable` wrapper.

#![allow(unsafe_code)]

use objc2::msg_send;
use objc2::runtime::AnyObject;

use reims_vgpu_vulkan::core::platform::function_table::VisibleFunctionTable;
use reims_vgpu_vulkan::core::platform::types::NsRange;
use reims_vgpu_vulkan::core::raise::RaiseResult;

use crate::MetalPlatform;
use crate::objc_util::{define_mtl_handle, get_gpu_resource_id, send_get, send_return, to_ns_range};
use crate::resource::MetalFunctionHandle;

define_mtl_handle! {
    /// Wrapper around `id<MTLVisibleFunctionTable>`.
    pub struct MetalVisibleFunctionTable;
}

impl VisibleFunctionTable<MetalPlatform> for MetalVisibleFunctionTable {
    fn gpu_resource_id(&self) -> u64 {
        get_gpu_resource_id(self.as_obj())
    }

    fn allocated_size(&self) -> u64 {
        send_get("allocatedSize", || unsafe {
            msg_send![self.as_obj(), allocatedSize]
        })
    }

    fn resource_options(&self) -> u64 {
        send_get("resourceOptions", || unsafe {
            msg_send![self.as_obj(), resourceOptions]
        })
    }

    fn set_functions(
        &self,
        functions: &[Option<&MetalFunctionHandle>],
        range: NsRange,
    ) -> RaiseResult<()> {
        let ptrs: Vec<*const AnyObject> = functions
            .iter()
            .map(|f| f.map_or(std::ptr::null(), |h| h.as_ptr().cast_const()))
            .collect();
        let mtl_range = to_ns_range(range);
        send_return("setFunctions:withRange:", || unsafe {
            let _: () = msg_send![
                self.as_obj(),
                setFunctions: ptrs.as_ptr(),
                withRange: mtl_range
            ];
        })
    }
}
