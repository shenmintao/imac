//! `MTLRasterizationRateMap`, `MTLRasterizationRateMapDescriptor`, and
//! `MTLRasterizationRateLayerDescriptor` wrappers.

#![allow(unsafe_code)]

use std::ffi::c_void;

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::AnyObject;
use objc2::{msg_send, sel};
use objc2_metal::{MTLSamplePosition, MTLSize, MTLSizeAndAlign};

use reims_vgpu_vulkan::core::host::HostPtr;
use reims_vgpu_vulkan::core::platform::rate_map::{
    RateMap, RateMapDescriptor, RateMapLayerDescriptor,
};
use reims_vgpu_vulkan::core::platform::types::{MtlCoordinate2D, MtlSize, SizeAndAlign};
use reims_vgpu_vulkan::core::platform::values::RateMapDesc;
use reims_vgpu_vulkan::core::raise::{OnFault, RaiseResult};

use crate::MetalPlatform;
use crate::objc_util::{
    define_mtl_handle, from_mtl_size, from_sample_pos, from_size_and_align, get_class, responds,
    send_get, send_raise, send_return, to_mtl_size, to_sample_pos, unreachable_class,
};
use crate::resource::MetalBuffer;

define_mtl_handle! {
    /// Wrapper around `id<MTLRasterizationRateMap>`.
    pub struct MetalRateMap;
    /// Wrapper around `MTLRasterizationRateMapDescriptor`.
    pub struct MetalRateMapDescriptor;
    /// Wrapper around `MTLRasterizationRateLayerDescriptor`.
    pub struct MetalRateMapLayerDescriptor;
}

impl MetalRateMapDescriptor {
    /// Creates an `MTLRasterizationRateMapDescriptor` from a [`RateMapDesc`].
    pub(crate) fn from_desc(desc: &RateMapDesc) -> Self {
        let cls = get_class(c"MTLRasterizationRateMapDescriptor")
            .unwrap_or_else(|| unreachable_class("MTLRasterizationRateMapDescriptor"));
        let obj: Retained<AnyObject> = send_get("new", || unsafe { msg_send![cls, new] });
        let d = Self::from_retained(obj);
        let o = d.as_obj();
        send_get("setScreenSize:", || unsafe {
            let _: () = msg_send![o, setScreenSize: to_mtl_size(desc.screen_size)];
        });
        if let Some(m) = desc.mutability
            && responds(o, sel!(setMutability:))
        {
            send_get("setMutability:", || unsafe {
                let _: () = msg_send![o, setMutability: m];
            });
        }
        if let Some(f) = desc.min_factor
            && responds(o, sel!(setMinFactor:))
        {
            send_get("setMinFactor:", || unsafe {
                let _: () = msg_send![o, setMinFactor: f];
            });
        }
        d
    }
}

impl MetalRateMapLayerDescriptor {
    /// `[[MTLRasterizationRateLayerDescriptor alloc] initWithSampleCount:]`.
    pub(crate) fn new_with_sample_count(
        on: OnFault,
        sample_count: MtlSize,
    ) -> RaiseResult<Option<Self>> {
        let cls = get_class(c"MTLRasterizationRateLayerDescriptor")
            .unwrap_or_else(|| unreachable_class("MTLRasterizationRateLayerDescriptor"));
        let mtl_size = to_mtl_size(sample_count);
        let obj: Option<Retained<AnyObject>> = send_raise("initWithSampleCount:", on, || unsafe {
            let alloc: *mut AnyObject = msg_send![cls, alloc];
            let raw: *mut AnyObject = msg_send![alloc, initWithSampleCount: mtl_size];
            std::ptr::NonNull::new(raw).and_then(|nn| Retained::from_raw(nn.as_ptr()))
        })?;
        Ok(obj.map(Self::from_retained))
    }
}

impl RateMap<MetalPlatform> for MetalRateMap {
    fn copy_parameter_data(&self, buffer: &MetalBuffer, offset: u64) -> RaiseResult<()> {
        send_return("copyParameterDataToBuffer:offset:", || unsafe {
            let _: () = msg_send![
                self.as_obj(),
                copyParameterDataToBuffer: buffer.as_obj(),
                offset: offset
            ];
        })
    }

    fn layer_count(&self) -> u64 {
        send_get("layerCount", || unsafe {
            msg_send![self.as_obj(), layerCount]
        })
    }

    fn physical_to_screen(
        &self,
        physical_coordinates: MtlCoordinate2D,
        layer_index: u64,
    ) -> RaiseResult<MtlCoordinate2D> {
        let pt: MTLSamplePosition =
            send_return("mapPhysicalToScreenCoordinates:forLayer:", || unsafe {
                msg_send![
                    self.as_obj(),
                    mapPhysicalToScreenCoordinates: to_sample_pos(physical_coordinates),
                    forLayer: layer_index
                ]
            })?;
        Ok(from_sample_pos(pt))
    }

    fn screen_to_physical(
        &self,
        screen_coordinates: MtlCoordinate2D,
        layer_index: u64,
    ) -> RaiseResult<MtlCoordinate2D> {
        let pt: MTLSamplePosition =
            send_return("mapScreenToPhysicalCoordinates:forLayer:", || unsafe {
                msg_send![
                    self.as_obj(),
                    mapScreenToPhysicalCoordinates: to_sample_pos(screen_coordinates),
                    forLayer: layer_index
                ]
            })?;
        Ok(from_sample_pos(pt))
    }

    fn mutability(&self) -> u64 {
        if !responds(self.as_obj(), sel!(mutability)) {
            return 0;
        }
        send_get("mutability", || unsafe {
            msg_send![self.as_obj(), mutability]
        })
    }

    fn parameter_buffer_size_and_align(&self) -> SizeAndAlign {
        let sa: MTLSizeAndAlign = send_get("parameterBufferSizeAndAlign", || unsafe {
            msg_send![self.as_obj(), parameterBufferSizeAndAlign]
        });
        from_size_and_align(sa)
    }

    fn physical_granularity(&self) -> MtlSize {
        let sz: MTLSize = send_get("physicalGranularity", || unsafe {
            msg_send![self.as_obj(), physicalGranularity]
        });
        from_mtl_size(sz)
    }

    fn physical_size(&self, layer_index: u64) -> RaiseResult<MtlSize> {
        let sz: MTLSize = send_return("physicalSizeForLayer:", || unsafe {
            msg_send![self.as_obj(), physicalSizeForLayer: layer_index]
        })?;
        Ok(from_mtl_size(sz))
    }

    fn screen_size(&self) -> MtlSize {
        let sz: MTLSize = send_get("screenSize", || unsafe {
            msg_send![self.as_obj(), screenSize]
        });
        from_mtl_size(sz)
    }

    fn reset(&self, descriptor: &MetalRateMapDescriptor) {
        if responds(self.as_obj(), sel!(resetUsingDescriptor:)) {
            send_get("resetUsingDescriptor:", || unsafe {
                let _: () = msg_send![self.as_obj(), resetUsingDescriptor: descriptor.as_obj()];
            });
        }
    }
}

impl RateMapDescriptor<MetalPlatform> for MetalRateMapDescriptor {
    fn set_layer(
        &self,
        on: OnFault,
        layer: &MetalRateMapLayerDescriptor,
        layer_index: u64,
    ) -> RaiseResult<()> {
        send_raise("setLayer:atIndex:", on, || unsafe {
            let _: () = msg_send![
                self.as_obj(),
                setLayer: layer.as_obj(),
                atIndex: layer_index
            ];
        })
    }

    fn layer_count(&self) -> u64 {
        send_get("layerCount", || unsafe {
            msg_send![self.as_obj(), layerCount]
        })
    }

    fn layer(
        &self,
        on: OnFault,
        layer_index: u64,
    ) -> RaiseResult<Option<MetalRateMapLayerDescriptor>> {
        autoreleasepool(|_| {
            let layers: Option<Retained<AnyObject>> =
                send_get("layers", || unsafe { msg_send![self.as_obj(), layers] });
            let Some(layers) = layers else {
                return Ok(None);
            };
            let item: Option<Retained<AnyObject>> =
                send_raise("objectAtIndexedSubscript:", on, || unsafe {
                    msg_send![&*layers, objectAtIndexedSubscript: layer_index]
                })?;
            Ok(item.map(MetalRateMapLayerDescriptor::from_retained))
        })
    }
}

impl RateMapLayerDescriptor for MetalRateMapLayerDescriptor {
    fn horizontal_sample_storage(&self) -> HostPtr {
        let p: *mut f32 = send_get("horizontalSampleStorage", || unsafe {
            msg_send![self.as_obj(), horizontalSampleStorage]
        });
        HostPtr::from_ptr(p.cast::<c_void>())
    }

    fn sample_count(&self) -> MtlSize {
        let sz: MTLSize = send_get("sampleCount", || unsafe {
            msg_send![self.as_obj(), sampleCount]
        });
        from_mtl_size(sz)
    }

    fn vertical_sample_storage(&self) -> HostPtr {
        let p: *mut f32 = send_get("verticalSampleStorage", || unsafe {
            msg_send![self.as_obj(), verticalSampleStorage]
        });
        HostPtr::from_ptr(p.cast::<c_void>())
    }
}
