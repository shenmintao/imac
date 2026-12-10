//! Built-in display present and video shaders compiled natively via Metal.

#![allow(unsafe_code)]

use objc2::msg_send;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::AnyObject;

use reims_vgpu_vulkan::core::platform::types::NsErrorText;

use crate::objc_util::{ns_error_to_text, ns_string, send_get};
use crate::resource::MetalLibrary;

/// MSL source for display presentation, display-pipe colour LUTs, and video fill kernels.
const SHADERS_MSL: &str = include_str!("shaders.metal");

/// Compiles [`SHADERS_MSL`] on `device` via `newLibraryWithSource:options:error:`.
pub(crate) fn compile_shader_library(
    device: &AnyObject,
) -> Result<Option<MetalLibrary>, NsErrorText> {
    autoreleasepool(|_| {
        let src = ns_string(SHADERS_MSL);
        let mut err: *mut AnyObject = std::ptr::null_mut();
        let lib: Option<Retained<AnyObject>> =
            send_get("newLibraryWithSource:options:error:", || {
                // SAFETY: `device` is a valid `id<MTLDevice>`; `src` is a valid `NSString`;
                // `options` is nil; `err` is an out-pointer to an autoreleased `NSError *`.
                unsafe {
                    msg_send![
                        device,
                        newLibraryWithSource: &*src,
                        options: std::ptr::null::<AnyObject>(),
                        error: &mut err
                    ]
                }
            });
        match lib {
            Some(l) => Ok(Some(MetalLibrary::from_retained(l))),
            None => {
                if err.is_null() {
                    Ok(None)
                } else {
                    // SAFETY: `err` was populated by Metal inside this autoreleasepool.
                    Err(unsafe { ns_error_to_text(err) })
                }
            }
        }
    })
}
