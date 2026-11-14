//! Read-only GPU input for the verified Welford executor.
#![cfg_attr(target_arch="nvptx64",no_std)]
#![allow(unused)]
use gpu_model::*;
use kbv_idx::*;
use kbv_orders::*;
use kbv_moments::*;
use vstd::prelude::*;
verus! {
pub struct DeviceInput<'a> {pub data:&'a GlobalIn}
impl<'a> Input for DeviceInput<'a> {
 open spec fn input_values(&self)->Seq<f32> {self.data.view()}
 fn input_read(&self,i:u64)->(r:f32) {self.data.read(i)}
}
}
