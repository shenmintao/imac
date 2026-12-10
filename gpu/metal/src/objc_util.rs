//! Objective-C runtime and exception helpers for native Metal calls.

#![allow(unsafe_code)]

use std::ffi::{CStr, c_char, c_void};
use std::ptr::NonNull;

use objc2::encode::{Encode, Encoding};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyClass, AnyObject, Bool, Sel};
use objc2::{msg_send, sel};
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTLClearColor, MTLOrigin, MTLRegion, MTLSamplePosition, MTLScissorRect, MTLSize,
    MTLSizeAndAlign, MTLTextureSwizzle, MTLTextureSwizzleChannels,
    MTLVertexAmplificationViewMapping, MTLViewport,
};

use reims_vgpu_vulkan::core::platform::types::{
    ClearColor, MtlOrigin, MtlRegion, MtlSamplePosition, MtlScissorRect, MtlSize, NsErrorText,
    NsRange, SizeAndAlign, Swizzle, VertexAmplificationViewMapping,
};
use reims_vgpu_vulkan::core::platform::{Handle, ObjId};
use reims_vgpu_vulkan::core::raise::{OnFault, Raise, RaiseResult};
use reims_vgpu_vulkan::os::msg;

/// Thread-safe retained handle to an Objective-C Metal object.
#[repr(transparent)]
pub struct ObjHandle(Retained<AnyObject>);

// SAFETY: Metal objects use atomic retain/release and are thread-safe to pass between threads
// following Metal's command encoding contract.
unsafe impl Send for ObjHandle {}
// SAFETY: Shared references only send thread-safe Metal/ObjC selectors.
unsafe impl Sync for ObjHandle {}

impl std::fmt::Debug for ObjHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ObjHandle({:#x})", self.id().0)
    }
}

impl ObjHandle {
    /// Wraps an already-retained Objective-C object.
    #[inline]
    pub fn from_retained(obj: Retained<AnyObject>) -> Self {
        Self(obj)
    }

    /// Retains a non-null raw pointer, returning `None` if null.
    ///
    /// # Safety
    /// `ptr` must be null or a valid live Objective-C object pointer.
    #[inline]
    pub unsafe fn retain_ptr(ptr: *mut AnyObject) -> Option<Self> {
        let nn = NonNull::new(ptr)?;
        // SAFETY: caller guarantees `ptr` is a valid Objective-C object.
        unsafe { Retained::retain(nn.as_ptr()) }.map(Self)
    }

    /// Borrows the underlying Objective-C object.
    #[inline]
    pub fn as_obj(&self) -> &AnyObject {
        &self.0
    }

    /// Raw pointer to the underlying Objective-C object.
    #[inline]
    pub fn as_ptr(&self) -> *mut AnyObject {
        Retained::as_ptr(&self.0).cast_mut()
    }

    /// Clones the retained handle (`[obj retain]`).
    #[inline]
    pub fn clone_ref(&self) -> Self {
        Self(self.0.clone())
    }

    /// Object identity (its address).
    #[inline]
    pub fn id(&self) -> ObjId {
        ObjId(Retained::as_ptr(&self.0) as usize as u64)
    }
}

impl Handle for ObjHandle {
    #[inline]
    fn clone_ref(&self) -> Self {
        ObjHandle::clone_ref(self)
    }

    #[inline]
    fn id(&self) -> ObjId {
        ObjHandle::id(self)
    }
}

/// Defines a strongly-typed newtype wrapper over [`ObjHandle`] implementing [`Handle`].
macro_rules! define_mtl_handle {
    ($($(#[$meta:meta])* $vis:vis struct $name:ident;)+) => {
        $(
            $(#[$meta])*
            #[derive(Debug)]
            #[repr(transparent)]
            $vis struct $name(pub(crate) $crate::objc_util::ObjHandle);

            impl $name {
                #[inline]
                pub(crate) fn from_retained(obj: objc2::rc::Retained<objc2::runtime::AnyObject>) -> Self {
                    Self($crate::objc_util::ObjHandle::from_retained(obj))
                }

                #[inline]
                #[allow(dead_code)]
                pub(crate) fn as_obj(&self) -> &objc2::runtime::AnyObject {
                    self.0.as_obj()
                }

                #[inline]
                #[allow(dead_code)]
                pub(crate) fn as_ptr(&self) -> *mut objc2::runtime::AnyObject {
                    self.0.as_ptr()
                }
            }

            impl reims_vgpu_vulkan::core::platform::Handle for $name {
                #[inline]
                fn clone_ref(&self) -> Self {
                    Self(self.0.clone_ref())
                }

                #[inline]
                fn id(&self) -> reims_vgpu_vulkan::core::platform::ObjId {
                    self.0.id()
                }
            }
        )+
    };
}
pub(crate) use define_mtl_handle;

/// Converts a caught Objective-C exception into a [`Raise`].
fn caught_to_raise(c: msg::Caught) -> Raise {
    let raise = Raise::platform(c.sel);
    match (c.name.is_empty(), c.reason.is_empty()) {
        (true, true) => raise,
        (false, true) => raise.with_detail(format!("exception {}", c.name)),
        (true, false) => raise.with_detail(format!("exception: {}", c.reason)),
        (false, false) => raise.with_detail(format!("exception {}: {}", c.name, c.reason)),
    }
}

/// Sends a call whose raise dies immediately at the call site.
#[inline]
pub fn send_get<R>(sel_name: &'static str, f: impl FnOnce() -> R) -> R {
    msg::get(sel_name, f)
}

/// Sends a call that catches Objective-C exceptions and dispatches them via `on`.
#[inline]
pub fn send_raise<R>(sel_name: &'static str, on: OnFault, f: impl FnOnce() -> R) -> RaiseResult<R> {
    match msg::catch(sel_name, f) {
        Ok(v) => Ok(v),
        Err(c) => on.throw(caught_to_raise(c)),
    }
}

/// Sends a call that catches Objective-C exceptions and returns `Err(Raise)`.
#[inline]
pub fn send_return<R>(sel_name: &'static str, f: impl FnOnce() -> R) -> RaiseResult<R> {
    send_raise(sel_name, OnFault::Return, f)
}

/// Looks up an Objective-C class by name.
#[inline]
pub fn get_class(name: &CStr) -> Option<&'static AnyClass> {
    AnyClass::get(name)
}

/// Checks whether an object responds to `sel`.
#[inline]
pub fn responds(obj: &AnyObject, s: Sel) -> bool {
    send_get("respondsToSelector:", || {
        let b: Bool = unsafe { msg_send![obj, respondsToSelector: s] };
        b.as_bool()
    })
}

/// Creates an `NSString` from a Rust `&str`.
#[inline]
pub fn ns_string(s: &str) -> Retained<NSString> {
    NSString::from_str(s)
}

/// Reads an `NSString *` (nullable) into a Rust `String`.
///
/// # Safety
/// `ptr` must be null or a valid `NSString` pointer.
pub unsafe fn ns_string_to_rust(ptr: *mut AnyObject) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    autoreleasepool(|_| {
        // SAFETY: caller guarantees `ptr` is a valid `NSString`.
        let utf8: *const c_char = unsafe { msg_send![ptr, UTF8String] };
        if utf8.is_null() {
            return None;
        }
        // SAFETY: `UTF8String` returns a valid NUL-terminated C string inside the autoreleasepool.
        Some(unsafe { CStr::from_ptr(utf8) }.to_string_lossy().into_owned())
    })
}

/// Converts a nullable `NSError *` into [`NsErrorText`].
///
/// # Safety
/// `err` must be null or a valid `NSError` pointer.
pub unsafe fn ns_error_to_text(err: *mut AnyObject) -> NsErrorText {
    if err.is_null() {
        return NsErrorText {
            domain: "Metal".to_owned(),
            code: 0,
            description: "unknown Metal error".to_owned(),
        };
    }
    autoreleasepool(|_| {
        // SAFETY: caller guarantees `err` is a valid `NSError`.
        let domain_ptr: *mut AnyObject = unsafe { msg_send![err, domain] };
        let code: i64 = unsafe { msg_send![err, code] };
        let desc_ptr: *mut AnyObject = unsafe { msg_send![err, localizedDescription] };
        let domain = unsafe { ns_string_to_rust(domain_ptr) }.unwrap_or_default();
        let description = unsafe { ns_string_to_rust(desc_ptr) }.unwrap_or_default();
        NsErrorText {
            domain,
            code,
            description,
        }
    })
}

/// `MTLResourceID` (`{MTLResourceID=Q}`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RawResourceId(pub u64);

// SAFETY: Matches Apple's `typedef struct MTLResourceID { uint64_t _impl; } MTLResourceID;`
// whose ObjC runtime encoding on AGX is `{MTLResourceID=Q}`.
unsafe impl Encode for RawResourceId {
    const ENCODING: Encoding = Encoding::Struct("MTLResourceID", &[Encoding::ULongLong]);
}

/// Reads `gpuResourceID` from any Metal object that implements it.
#[inline]
pub fn get_gpu_resource_id(obj: &AnyObject) -> u64 {
    send_get("gpuResourceID", || {
        // SAFETY: `gpuResourceID` returns `{MTLResourceID=Q}`.
        let id: RawResourceId = unsafe { msg_send![obj, gpuResourceID] };
        id.0
    })
}

/// Reads `resourceIndex` (SPI) from a Metal object if it responds to it, else 0.
#[inline]
pub fn get_resource_index(obj: &AnyObject) -> u64 {
    if !responds(obj, sel!(resourceIndex)) {
        return 0;
    }
    send_get("resourceIndex", || {
        // SAFETY: checked `respondsToSelector:` for `Q16@0:8` getter.
        unsafe { msg_send![obj, resourceIndex] }
    })
}

/// Reads `uniqueIdentifier` (SPI) from a Metal object if it responds to it, else pointer identity.
#[inline]
pub fn get_unique_identifier(obj: &AnyObject) -> u64 {
    if !responds(obj, sel!(uniqueIdentifier)) {
        return (obj as *const AnyObject) as usize as u64;
    }
    send_get("uniqueIdentifier", || {
        // SAFETY: checked `respondsToSelector:` for `Q16@0:8` getter.
        unsafe { msg_send![obj, uniqueIdentifier] }
    })
}

// ---- `dispatch_data_t` creation (libSystem) ----

unsafe extern "C" {
    fn dispatch_data_create(
        buffer: *const c_void,
        size: usize,
        queue: *mut c_void,
        destructor: *const c_void,
    ) -> *mut AnyObject;
}

/// Copies `bytes` into an owned `dispatch_data_t` (which is an Objective-C object on macOS).
pub fn dispatch_data_from_bytes(bytes: &[u8]) -> Option<ObjHandle> {
    // `DISPATCH_DATA_DESTRUCTOR_DEFAULT` is NULL: libdispatch copies the bytes.
    // SAFETY: `bytes.as_ptr()` is valid for `bytes.len()` bytes; `dispatch_data_create` returns a
    // +1 retained `OS_dispatch_data` object (or NULL on OOM).
    let raw = unsafe {
        dispatch_data_create(
            bytes.as_ptr().cast::<c_void>(),
            bytes.len(),
            std::ptr::null_mut(),
            std::ptr::null(),
        )
    };
    let nn = NonNull::new(raw)?;
    // SAFETY: `dispatch_data_create` returns an owned (+1) Objective-C object.
    unsafe { Retained::from_raw(nn.as_ptr()) }.map(ObjHandle::from_retained)
}

/// Builds an `NSArray` from a slice of `*const AnyObject` pointers.
///
/// # Safety
/// Every pointer in `ptrs` must be a valid non-null Objective-C object pointer.
pub unsafe fn ns_array_from_ptrs(ptrs: &[*const AnyObject]) -> Retained<AnyObject> {
    let cls = get_class(c"NSArray").unwrap_or_else(|| unreachable_class("NSArray"));
    send_get("arrayWithObjects:count:", || {
        // SAFETY: `ptrs` holds valid non-null ObjC objects for `ptrs.len()`.
        let arr: Retained<AnyObject> = unsafe {
            msg_send![cls, arrayWithObjects: ptrs.as_ptr(), count: ptrs.len()]
        };
        arr
    })
}

/// Aborts cleanly if a core Foundation/Metal class is unexpectedly missing.
pub fn unreachable_class(name: &'static str) -> ! {
    Raise::platform(name)
        .with_detail(format!("Objective-C class {name} not found"))
        .fatal()
}

// ---- Value conversions between `reims_vgpu_vulkan::core::platform::types` and `objc2-metal` ----

#[inline]
pub const fn to_mtl_size(s: MtlSize) -> MTLSize {
    MTLSize {
        width: s.width as usize,
        height: s.height as usize,
        depth: s.depth as usize,
    }
}

#[inline]
pub const fn from_mtl_size(s: MTLSize) -> MtlSize {
    MtlSize {
        width: s.width as u64,
        height: s.height as u64,
        depth: s.depth as u64,
    }
}

#[inline]
pub const fn to_mtl_origin(o: MtlOrigin) -> MTLOrigin {
    MTLOrigin {
        x: o.x as usize,
        y: o.y as usize,
        z: o.z as usize,
    }
}

#[inline]
pub const fn from_mtl_origin(o: MTLOrigin) -> MtlOrigin {
    MtlOrigin {
        x: o.x as u64,
        y: o.y as u64,
        z: o.z as u64,
    }
}

#[inline]
pub const fn to_mtl_region(r: MtlRegion) -> MTLRegion {
    MTLRegion {
        origin: to_mtl_origin(r.origin),
        size: to_mtl_size(r.size),
    }
}

#[inline]
pub const fn from_mtl_region(r: MTLRegion) -> MtlRegion {
    MtlRegion {
        origin: from_mtl_origin(r.origin),
        size: from_mtl_size(r.size),
    }
}

#[inline]
pub const fn to_ns_range(r: NsRange) -> NSRange {
    NSRange {
        location: r.location as usize,
        length: r.length as usize,
    }
}

#[inline]
pub const fn from_size_and_align(s: MTLSizeAndAlign) -> SizeAndAlign {
    SizeAndAlign {
        size: s.size as u64,
        align: s.align as u64,
    }
}

#[inline]
pub const fn to_clear_color(c: ClearColor) -> MTLClearColor {
    MTLClearColor {
        red: c.red,
        green: c.green,
        blue: c.blue,
        alpha: c.alpha,
    }
}

#[inline]
pub const fn to_swizzle(s: Swizzle) -> MTLTextureSwizzleChannels {
    MTLTextureSwizzleChannels {
        red: MTLTextureSwizzle(s.red),
        green: MTLTextureSwizzle(s.green),
        blue: MTLTextureSwizzle(s.blue),
        alpha: MTLTextureSwizzle(s.alpha),
    }
}

#[inline]
pub const fn to_viewport(v: reims_vgpu_vulkan::core::platform::types::MtlViewport) -> MTLViewport {
    MTLViewport {
        originX: v.origin_x,
        originY: v.origin_y,
        width: v.width,
        height: v.height,
        znear: v.znear,
        zfar: v.zfar,
    }
}

#[inline]
pub const fn to_scissor(s: MtlScissorRect) -> MTLScissorRect {
    MTLScissorRect {
        x: s.x as usize,
        y: s.y as usize,
        width: s.width as usize,
        height: s.height as usize,
    }
}

#[inline]
pub const fn to_sample_pos(p: MtlSamplePosition) -> MTLSamplePosition {
    MTLSamplePosition { x: p.x, y: p.y }
}

#[inline]
pub const fn from_sample_pos(p: MTLSamplePosition) -> MtlSamplePosition {
    MtlSamplePosition { x: p.x, y: p.y }
}

#[inline]
pub const fn to_view_mapping(
    m: VertexAmplificationViewMapping,
) -> MTLVertexAmplificationViewMapping {
    MTLVertexAmplificationViewMapping {
        viewportArrayIndexOffset: m.viewport_array_index_offset,
        renderTargetArrayIndexOffset: m.render_target_array_index_offset,
    }
}
