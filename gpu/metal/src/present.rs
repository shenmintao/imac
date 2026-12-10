//! Direct `CAMetalLayer` presentation on Apple Silicon without Vulkan swapchains.

#![allow(unsafe_code)]

use std::ffi::c_void;

use objc2::encode::{Encode, Encoding};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyObject, Bool};
use objc2::msg_send;

use reims_vgpu_vulkan::core::platform::Handle as _;

use crate::command::MetalCommandBuffer;
use crate::device::MetalDevice;
use crate::objc_util::{ObjHandle, send_get};
use crate::resource::MetalTexture;

/// `CGSize` (`{CGSize=dd}`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct CgSize {
    width: f64,
    height: f64,
}

// SAFETY: Matches CoreGraphics `struct CGSize { CGFloat width; CGFloat height; }` on 64-bit macOS.
unsafe impl Encode for CgSize {
    const ENCODING: Encoding = Encoding::Struct("CGSize", &[Encoding::Double, Encoding::Double]);
}

/// A single acquired `id<CAMetalDrawable>` together with its wrapped [`MetalTexture`].
pub struct MetalDrawable {
    drawable: ObjHandle,
    texture: MetalTexture,
}

impl MetalDrawable {
    /// The drawable's backing texture (target of `ScanoutDraw::encode`).
    #[inline]
    pub fn texture(&self) -> &MetalTexture {
        &self.texture
    }

    /// Encodes `-[MTLCommandBuffer presentDrawable:]` for this drawable.
    pub fn encode_present(&self, cb: &MetalCommandBuffer) {
        cb.present_drawable(self.drawable.as_obj());
    }
}

/// Direct `CAMetalLayer` swapchain bound to a [`MetalDevice`].
pub struct MetalLayerSwapchain {
    layer: ObjHandle,
    device: MetalDevice,
    last_size: (u64, u64),
}

impl MetalLayerSwapchain {
    /// Attaches `device` to a raw `CAMetalLayer *` pointer obtained from the window crate.
    ///
    /// # Safety
    /// `layer_ptr` must be a valid non-null `CAMetalLayer` Objective-C object pointer that stays
    /// alive while this swapchain is created.
    pub unsafe fn new(layer_ptr: *const c_void, device: MetalDevice) -> Option<Self> {
        let layer = unsafe { ObjHandle::retain_ptr(layer_ptr.cast_mut().cast::<AnyObject>()) }?;
        let l = layer.as_obj();
        send_get("CAMetalLayer setup", || unsafe {
            let _: () = msg_send![l, setDevice: device.as_obj()];
            // MTLPixelFormatBGRA8Unorm = 80
            let _: () = msg_send![l, setPixelFormat: 80u64];
            // Allow readback / shown-pixels middle-row blits cleanly.
            let _: () = msg_send![l, setFramebufferOnly: Bool::new(false)];
            let _: () = msg_send![l, setDisplaySyncEnabled: Bool::new(true)];
        });
        Some(Self {
            layer,
            device,
            last_size: (0, 0),
        })
    }

    /// Updates `drawableSize` if needed and acquires the next `CAMetalDrawable`.
    /// Returns `None` if CoreAnimation has no drawable ready right now (caller returns `Drawn::Retry`).
    pub fn acquire(&mut self, drawable_size: (u64, u64)) -> Option<MetalDrawable> {
        let (w, h) = drawable_size;
        if w == 0 || h == 0 {
            return None;
        }
        let l = self.layer.as_obj();
        if self.last_size != drawable_size {
            let sz = CgSize {
                width: w as f64,
                height: h as f64,
            };
            send_get("setDrawableSize:", || unsafe {
                let _: () = msg_send![l, setDrawableSize: sz];
            });
            self.last_size = drawable_size;
        }

        autoreleasepool(|_| {
            let dr: Option<Retained<AnyObject>> =
                send_get("nextDrawable", || unsafe { msg_send![l, nextDrawable] });
            let dr = dr?;
            let tex: Option<Retained<AnyObject>> =
                send_get("texture", || unsafe { msg_send![&*dr, texture] });
            let tex = tex?;
            Some(MetalDrawable {
                drawable: ObjHandle::from_retained(dr),
                texture: MetalTexture::new(tex, self.device.clone_ref()),
            })
        })
    }
}
