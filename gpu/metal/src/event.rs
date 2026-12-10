//! `MTLSharedEvent` and `MTLSharedEventListener` wrappers.

#![allow(unsafe_code)]

use block2::RcBlock;
use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, Bool};
use parking_lot::Mutex;

use reims_vgpu_vulkan::core::platform::event::{Notification, SharedEvent};
use reims_vgpu_vulkan::core::raise::RaiseResult;
use reims_vgpu_vulkan::core::rt::enter_ours;

use crate::MetalPlatform;
use crate::objc_util::{
    define_mtl_handle, get_class, send_get, send_return, unreachable_class,
};

define_mtl_handle! {
    /// Wrapper around `id<MTLSharedEvent>`.
    pub struct MetalSharedEvent;
    /// Wrapper around `MTLSharedEventListener`.
    pub struct MetalSharedEventListener;
}

impl MetalSharedEventListener {
    /// `[MTLSharedEventListener new]`.
    pub(crate) fn new_default() -> Self {
        let cls = get_class(c"MTLSharedEventListener")
            .unwrap_or_else(|| unreachable_class("MTLSharedEventListener"));
        let obj: Retained<AnyObject> = send_get("new", || unsafe { msg_send![cls, new] });
        Self::from_retained(obj)
    }
}

impl SharedEvent<MetalPlatform> for MetalSharedEvent {
    fn set_signaled_value(&self, signaled_value: u64) -> RaiseResult<()> {
        send_return("setSignaledValue:", || unsafe {
            let _: () = msg_send![self.as_obj(), setSignaledValue: signaled_value];
        })
    }

    fn signaled_value(&self) -> u64 {
        send_get("signaledValue", || unsafe {
            msg_send![self.as_obj(), signaledValue]
        })
    }

    fn wait_until_signaled_value(&self, value: u64, milliseconds: u64) -> bool {
        send_get("waitUntilSignaledValue:timeoutMS:", || {
            let b: Bool = unsafe {
                msg_send![
                    self.as_obj(),
                    waitUntilSignaledValue: value,
                    timeoutMS: milliseconds
                ]
            };
            b.as_bool()
        })
    }

    fn notify_listener(
        &self,
        listener: &MetalSharedEventListener,
        value: u64,
        block: Notification,
    ) -> RaiseResult<()> {
        let cell = Mutex::new(Some(block));
        let objc_block = RcBlock::new(move |_event: *mut AnyObject, _val: u64| {
            let _ours = enter_ours();
            if let Some(cb) = cell.lock().take() {
                cb();
            }
        });
        send_return("notifyListener:atValue:block:", || unsafe {
            let _: () = msg_send![
                self.as_obj(),
                notifyListener: listener.as_obj(),
                atValue: value,
                block: &*objc_block
            ];
        })
    }
}
