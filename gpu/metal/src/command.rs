//! `MTLCommandQueue`, `MTLCommandBuffer`, and in-flight command buffer tracking.

#![allow(unsafe_code)]

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use block2::RcBlock;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::AnyObject;
use objc2::{msg_send, sel};
use parking_lot::{Condvar, Mutex};

use reims_vgpu_vulkan::core::platform::command::{
    CommandBuffer, CommandQueue, CompletedHandler, CompletedInfo, KeptWhole, PartCut,
    ScheduledHandler, run_completed,
};
use reims_vgpu_vulkan::core::platform::device::{SettleBounds, Settled};
use reims_vgpu_vulkan::core::platform::event::EventRef;
use reims_vgpu_vulkan::core::platform::types::{CommandBufferStatus, NsErrorText};
use reims_vgpu_vulkan::core::platform::values::ComputePassDesc;
use reims_vgpu_vulkan::core::platform::{Handle, ObjId};
use reims_vgpu_vulkan::core::raise::{OnFault, RaiseResult, refusals};
use reims_vgpu_vulkan::core::rt::enter_ours;

use crate::MetalPlatform;
use crate::blit::MetalBlitEncoder;
use crate::compute::MetalComputeEncoder;
use crate::descriptor::MetalRenderPassDescriptor;
use crate::device::MetalDevice;
use crate::event::MetalSharedEvent;
use crate::objc_util::{
    ObjHandle, get_class, ns_error_to_text, ns_string, responds, send_get, send_raise, send_return,
    unreachable_class,
};
use crate::render::MetalRenderEncoder;

/// Tracks committed command buffers on a [`MetalDevice`] so [`GpuDevice::settle`] and
/// [`GpuDevice::wait_idle`] can wait until every in-flight buffer has completed and run its
/// completion handlers.
#[derive(Default)]
pub(crate) struct InFlightTracker {
    state: Mutex<TrackerState>,
    cv: Condvar,
}

#[derive(Default)]
struct TrackerState {
    next_id: u64,
    in_flight: HashSet<u64>,
}

impl InFlightTracker {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Registers a command buffer about to be committed and returns its ticket id.
    pub(crate) fn begin(&self) -> u64 {
        let mut st = self.state.lock();
        st.next_id = st.next_id.wrapping_add(1);
        let id = st.next_id;
        st.in_flight.insert(id);
        id
    }

    /// Marks ticket `id` settled (completed and handlers run, or commit failed).
    pub(crate) fn finish(&self, id: u64) {
        let mut st = self.state.lock();
        if st.in_flight.remove(&id) {
            self.cv.notify_all();
        }
    }

    /// Waits for all tickets currently in flight when the call begins, bounded by `bounds`.
    pub(crate) fn settle(
        &self,
        bounds: SettleBounds,
        waiting: &mut dyn FnMut(usize),
    ) -> Result<Settled, String> {
        let start = Instant::now();
        let mut last_progress = start;
        let mut max_quiet = std::time::Duration::ZERO;
        let mut noticed = false;

        let mut st = self.state.lock();
        let snapshot: Vec<u64> = st.in_flight.iter().copied().collect();
        let total = snapshot.len();
        if total == 0 {
            return Ok(Settled {
                waited: 0,
                quiet: std::time::Duration::ZERO,
            });
        }
        let mut remaining: HashSet<u64> = snapshot.into_iter().collect();

        loop {
            let before = remaining.len();
            remaining.retain(|id| st.in_flight.contains(id));
            let now = Instant::now();
            if remaining.len() < before {
                max_quiet = max_quiet.max(now.saturating_duration_since(last_progress));
                last_progress = now;
            }
            if remaining.is_empty() {
                max_quiet = max_quiet.max(now.saturating_duration_since(last_progress));
                return Ok(Settled {
                    waited: total,
                    quiet: max_quiet,
                });
            }
            let elapsed = now.saturating_duration_since(start);
            let quiet_elapsed = now.saturating_duration_since(last_progress);
            if !noticed && elapsed >= bounds.notice {
                noticed = true;
                let left = remaining.len();
                drop(st);
                waiting(left);
                st = self.state.lock();
                continue;
            }
            if elapsed >= bounds.ceiling {
                return Err(format!(
                    "settle ceiling {:?} exceeded with {} of {} Metal command buffers still in flight",
                    bounds.ceiling,
                    remaining.len(),
                    total
                ));
            }
            if quiet_elapsed >= bounds.quiet {
                return Err(format!(
                    "settle quiet bound {:?} exceeded with {} of {} Metal command buffers still in flight",
                    bounds.quiet,
                    remaining.len(),
                    total
                ));
            }
            let wait_ceiling = bounds.ceiling.saturating_sub(elapsed);
            let wait_quiet = bounds.quiet.saturating_sub(quiet_elapsed);
            let mut step = wait_ceiling.min(wait_quiet);
            if !noticed {
                let wait_notice = bounds.notice.saturating_sub(elapsed);
                step = step.min(wait_notice);
            }
            let _ = self.cv.wait_for(&mut st, step.max(std::time::Duration::from_millis(1)));
        }
    }

    /// Waits up to `limit` for all currently in-flight command buffers to settle.
    pub(crate) fn wait_idle(&self, limit: std::time::Duration) -> bool {
        let mut noop = |_: usize| {};
        self.settle(
            SettleBounds {
                quiet: limit,
                ceiling: limit,
                notice: limit,
            },
            &mut noop,
        )
        .is_ok()
    }
}

/// Wrapper around `id<MTLCommandQueue>`.
#[derive(Debug)]
pub struct MetalCommandQueue {
    obj: ObjHandle,
    device: MetalDevice,
}

impl MetalCommandQueue {
    pub(crate) fn new(obj: Retained<AnyObject>, device: MetalDevice) -> Self {
        Self {
            obj: ObjHandle::from_retained(obj),
            device,
        }
    }

    #[inline]
    pub(crate) fn as_obj(&self) -> &AnyObject {
        self.obj.as_obj()
    }
}

impl Handle for MetalCommandQueue {
    fn clone_ref(&self) -> Self {
        Self {
            obj: self.obj.clone_ref(),
            device: self.device.clone_ref(),
        }
    }

    fn id(&self) -> ObjId {
        self.obj.id()
    }
}

impl CommandQueue<MetalPlatform> for MetalCommandQueue {
    fn command_buffer(&self, on: OnFault) -> RaiseResult<Option<MetalCommandBuffer>> {
        let cb: Option<Retained<AnyObject>> = send_raise("commandBuffer", on, || {
            autoreleasepool(|_| unsafe { msg_send![self.as_obj(), commandBuffer] })
        })?;
        Ok(cb.map(|o| MetalCommandBuffer::new(o, self.device.clone_ref())))
    }

    fn set_label(&self, label: &str) {
        autoreleasepool(|_| {
            let s = ns_string(label);
            send_get("setLabel:", || unsafe {
                let _: () = msg_send![self.as_obj(), setLabel: &*s];
            });
        });
    }
}

/// Wrapper around `id<MTLCommandBuffer>`.
#[derive(Debug)]
pub struct MetalCommandBuffer {
    obj: ObjHandle,
    device: MetalDevice,
}

impl MetalCommandBuffer {
    pub(crate) fn new(obj: Retained<AnyObject>, device: MetalDevice) -> Self {
        Self {
            obj: ObjHandle::from_retained(obj),
            device,
        }
    }

    #[inline]
    pub(crate) fn as_obj(&self) -> &AnyObject {
        self.obj.as_obj()
    }

    /// Encodes `presentDrawable:` on this command buffer for native `CAMetalLayer` presentation.
    pub fn present_drawable(&self, drawable: &AnyObject) {
        send_get("presentDrawable:", || unsafe {
            let _: () = msg_send![self.as_obj(), presentDrawable: drawable];
        });
    }
}

impl Handle for MetalCommandBuffer {
    fn clone_ref(&self) -> Self {
        Self {
            obj: self.obj.clone_ref(),
            device: self.device.clone_ref(),
        }
    }

    fn id(&self) -> ObjId {
        self.obj.id()
    }
}

/// Reads status, error, and GPU timestamps from a completed `id<MTLCommandBuffer>`.
///
/// # Safety
/// `cb` must be a valid live `id<MTLCommandBuffer>`.
unsafe fn read_completed_info(cb: *mut AnyObject) -> CompletedInfo {
    if cb.is_null() {
        return CompletedInfo::default();
    }
    autoreleasepool(|_| {
        let status_raw: u64 = send_get("status", || unsafe { msg_send![cb, status] });
        let err_ptr: *mut AnyObject = send_get("error", || unsafe { msg_send![cb, error] });
        let error = if err_ptr.is_null() {
            None
        } else {
            Some(unsafe { ns_error_to_text(err_ptr) })
        };
        let gpu_start: f64 = send_get("GPUStartTime", || unsafe { msg_send![cb, GPUStartTime] });
        let gpu_end: f64 = send_get("GPUEndTime", || unsafe { msg_send![cb, GPUEndTime] });
        if status_raw == CommandBufferStatus::ERROR.0 || error.is_some() {
            log::warn!(
                target: "reims_vgpu_metal",
                "MTLCommandBuffer failed: status={status_raw} gpu=({gpu_start:.6}..{gpu_end:.6}) error={error:?}"
            );
        }
        CompletedInfo {
            status: CommandBufferStatus(status_raw),
            error,
            gpu_times_ns: CompletedInfo::gpu_times(gpu_start, gpu_end),
        }
    })
}

fn event_ref_ptr(event: Option<EventRef<'_, MetalPlatform>>) -> *mut AnyObject {
    match event {
        None => std::ptr::null_mut(),
        Some(EventRef::Event(e)) => e.as_ptr(),
        Some(EventRef::Shared(s)) => s.as_ptr(),
    }
}

impl CommandBuffer<MetalPlatform> for MetalCommandBuffer {
    fn add_completed_handler(&self, on: OnFault, block: CompletedHandler) -> RaiseResult<()> {
        let carried = refusals::carry();
        let state = Mutex::new(Some((carried, block)));
        let objc_block = RcBlock::new(move |cb: *mut AnyObject| {
            let _ours = enter_ours();
            if let Some((carried, cb_fn)) = state.lock().take() {
                run_completed(carried, || unsafe { read_completed_info(cb) }, cb_fn);
            }
        });
        send_raise("addCompletedHandler:", on, || unsafe {
            let _: () = msg_send![self.as_obj(), addCompletedHandler: &*objc_block];
        })
    }

    fn add_scheduled_handler(&self, on: OnFault, block: ScheduledHandler) -> RaiseResult<()> {
        let cell = Mutex::new(Some(block));
        let objc_block = RcBlock::new(move |_cb: *mut AnyObject| {
            let _ours = enter_ours();
            if let Some(cb_fn) = cell.lock().take() {
                cb_fn();
            }
        });
        send_raise("addScheduledHandler:", on, || unsafe {
            let _: () = msg_send![self.as_obj(), addScheduledHandler: &*objc_block];
        })
    }

    fn add_submission_handler(&self, on: OnFault, block: ScheduledHandler) -> RaiseResult<()> {
        // Metal tells of no point before scheduling, so its scheduled handler stands for it.
        self.add_scheduled_handler(on, block)
    }

    fn add_completion_seen_handler(&self, on: OnFault, block: CompletedHandler) -> RaiseResult<()> {
        // Metal reports completion on its completed-handler thread.
        self.add_completed_handler(on, block)
    }

    fn blit_encoder(&self, on: OnFault) -> RaiseResult<Option<MetalBlitEncoder>> {
        let enc: Option<Retained<AnyObject>> = send_raise("blitCommandEncoder", on, || {
            autoreleasepool(|_| unsafe { msg_send![self.as_obj(), blitCommandEncoder] })
        })?;
        Ok(enc.map(MetalBlitEncoder::from_retained))
    }

    fn commit(&self, on: OnFault) -> RaiseResult<()> {
        let tracker = self.device.tracker();
        let ticket = tracker.begin();
        let tracker_done = Arc::clone(&tracker);
        let done_block = RcBlock::new(move |_cb: *mut AnyObject| {
            let _ours = enter_ours();
            tracker_done.finish(ticket);
        });
        // Register our settle-tracking handler last so it fires after user completion handlers.
        if let Err(e) = send_raise("addCompletedHandler:", on, || unsafe {
            let _: () = msg_send![self.as_obj(), addCompletedHandler: &*done_block];
        }) {
            tracker.finish(ticket);
            return Err(e);
        }
        let res = send_raise("commit", on, || unsafe {
            let _: () = msg_send![self.as_obj(), commit];
        });
        if res.is_err() {
            tracker.finish(ticket);
        }
        res
    }

    fn compute_encoder(&self, on: OnFault) -> RaiseResult<Option<MetalComputeEncoder>> {
        let enc: Option<Retained<AnyObject>> = send_raise("computeCommandEncoder", on, || {
            autoreleasepool(|_| unsafe { msg_send![self.as_obj(), computeCommandEncoder] })
        })?;
        Ok(enc.map(MetalComputeEncoder::from_retained))
    }

    fn device(&self) -> Option<MetalDevice> {
        Some(self.device.clone_ref())
    }

    fn encode_signal(&self, event: Option<EventRef<'_, MetalPlatform>>, value: u64) -> RaiseResult<()> {
        let ptr = event_ref_ptr(event);
        send_return("encodeSignalEvent:value:", || unsafe {
            let _: () = msg_send![self.as_obj(), encodeSignalEvent: ptr, value: value];
        })
    }

    fn encode_signal_when_scheduled(
        &self,
        signal_event_scheduled: Option<&MetalSharedEvent>,
        value: u64,
    ) -> RaiseResult<()> {
        let ptr = signal_event_scheduled.map_or(std::ptr::null_mut(), |e| e.as_ptr());
        if responds(self.as_obj(), sel!(encodeSignalEventScheduled:value:)) {
            send_return("encodeSignalEventScheduled:value:", || unsafe {
                let _: () =
                    msg_send![self.as_obj(), encodeSignalEventScheduled: ptr, value: value];
            })
        } else {
            // Fallback to completion signal if SPI is absent.
            send_return("encodeSignalEvent:value:", || unsafe {
                let _: () = msg_send![self.as_obj(), encodeSignalEvent: ptr, value: value];
            })
        }
    }

    fn encode_wait(&self, event: Option<EventRef<'_, MetalPlatform>>, value: u64) -> RaiseResult<()> {
        let ptr = event_ref_ptr(event);
        send_return("encodeWaitForEvent:value:", || unsafe {
            let _: () = msg_send![self.as_obj(), encodeWaitForEvent: ptr, value: value];
        })
    }

    fn error(&self) -> Option<NsErrorText> {
        autoreleasepool(|_| {
            let err_ptr: *mut AnyObject =
                send_get("error", || unsafe { msg_send![self.as_obj(), error] });
            if err_ptr.is_null() {
                None
            } else {
                Some(unsafe { ns_error_to_text(err_ptr) })
            }
        })
    }

    fn render_encoder(
        &self,
        on: OnFault,
        render_pass_descriptor: &MetalRenderPassDescriptor,
    ) -> RaiseResult<Option<MetalRenderEncoder>> {
        let enc: Option<Retained<AnyObject>> =
            send_raise("renderCommandEncoderWithDescriptor:", on, || {
                autoreleasepool(|_| unsafe {
                    msg_send![
                        self.as_obj(),
                        renderCommandEncoderWithDescriptor: render_pass_descriptor.as_obj()
                    ]
                })
            })?;
        Ok(enc.map(MetalRenderEncoder::from_retained))
    }

    fn set_protection_options(&self, on: OnFault, options: u64) -> RaiseResult<()> {
        if !responds(self.as_obj(), sel!(setProtectionOptions:)) {
            return Ok(());
        }
        send_raise("setProtectionOptions:", on, || unsafe {
            let _: () = msg_send![self.as_obj(), setProtectionOptions: options];
        })
    }

    fn status(&self) -> CommandBufferStatus {
        let raw: u64 = send_get("status", || unsafe { msg_send![self.as_obj(), status] });
        CommandBufferStatus(raw)
    }

    fn wait_until_completed(&self, on: OnFault) -> RaiseResult<()> {
        send_raise("waitUntilCompleted", on, || unsafe {
            let _: () = msg_send![self.as_obj(), waitUntilCompleted];
        })
    }

    fn wait_until_scheduled(&self) -> RaiseResult<()> {
        send_return("waitUntilScheduled", || unsafe {
            let _: () = msg_send![self.as_obj(), waitUntilScheduled];
        })
    }

    fn compute_encoder_for_pass(
        &self,
        desc: &ComputePassDesc,
    ) -> RaiseResult<Option<MetalComputeEncoder>> {
        let cls = get_class(c"MTLComputePassDescriptor")
            .unwrap_or_else(|| unreachable_class("MTLComputePassDescriptor"));
        let enc: Option<Retained<AnyObject>> =
            send_return("computeCommandEncoderWithDescriptor:", || {
                autoreleasepool(|_| {
                    let pd: Retained<AnyObject> = unsafe { msg_send![cls, new] };
                    if let Some(dt) = desc.dispatch_type {
                        unsafe {
                            let _: () = msg_send![&*pd, setDispatchType: dt];
                        }
                    }
                    unsafe { msg_send![self.as_obj(), computeCommandEncoderWithDescriptor: &*pd] }
                })
            })?;
        Ok(enc.map(MetalComputeEncoder::from_retained))
    }

    fn part(&self, _on: OnFault) -> RaiseResult<Option<MetalCommandBuffer>> {
        // Native Metal submits directly without translation splits; keep command buffers whole.
        Ok(None)
    }

    fn commit_part(&self, _on: OnFault) -> RaiseResult<PartCut> {
        Ok(PartCut::Whole(KeptWhole::Committed))
    }

    fn fold(&self, _later: MetalCommandBuffer) {}
}
