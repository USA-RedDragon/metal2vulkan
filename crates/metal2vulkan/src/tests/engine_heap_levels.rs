//! An argument buffer's `read_write` texture asked for its mip level count
//! (`get_num_mip_levels`), and updated by a texture atomic (`atomic_fetch_min_explicit`).
//!
//! A heap element's storage view holds one level, which no query of it answers, so the count is
//! the level count of the sampled view the set-1 sampled array holds at the same element
//! (`HeapPlan::levels`): the group declares a sampled class beside its storage class. A texture
//! atomic's group is the `R32ui` class of its shape, an element of the same storage array as the
//! formatless class. No GPU is used; `llvm-as` assembles the kernels, and without it the tests
//! skip visibly.

use std::sync::atomic::{AtomicU64, Ordering};

use super::engine_word_phases::identity_profiles;
use crate::pipeline::link::{link, LinkInputs};
use crate::pipeline::sym::{
    HandleClass, ImageAccess, ImageDim, ResourceKind, SampledType, StorageFormatClass,
};
use crate::pipeline::testing::{compile_kept, link_and_validate, llvm_assemble, AssembleError};
use crate::vk;

const HEADER: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\ntarget triple = \"air64_v28-apple-macosx26.0.0\"\n\n";

/// Two kernels over the `texture2d_array<uint, read_write>` argument buffer 0 holds: `heap_levels`
/// stores its level count at buffer 1's `gid`, `heap_atomic_min` takes the minimum of texel
/// `(gid, 0)` of layer 0 and `gid`.
const KERNELS: &str = r#"%struct.T = type { ptr addrspace(1) }
define void @heap_levels(ptr addrspace(2) %r, ptr addrspace(1) %dst, i32 %gid) {
  %pt = getelementptr inbounds %struct.T, ptr addrspace(2) %r, i64 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  %n = call i32 @air.get_num_mip_levels_texture_2d_array(ptr addrspace(1) %t)
  %p = getelementptr inbounds i32, ptr addrspace(1) %dst, i32 %gid
  store i32 %n, ptr addrspace(1) %p, align 4
  ret void
}
define void @heap_atomic_min(ptr addrspace(2) %r, ptr addrspace(1) %dst, i32 %gid) {
  %pt = getelementptr inbounds %struct.T, ptr addrspace(2) %r, i64 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  %c = insertelement <2 x i32> zeroinitializer, i32 %gid, i64 0
  %v = insertelement <4 x i32> zeroinitializer, i32 %gid, i64 0
  %o = call <4 x i32> @air.atomic_fetch_min_explicit_texture_2d_array.u.v4i32(ptr addrspace(1) %t, <2 x i32> %c, i32 0, <4 x i32> %v, i32 0, i32 3)
  %old = extractelement <4 x i32> %o, i64 0
  %p = getelementptr inbounds i32, ptr addrspace(1) %dst, i32 %gid
  store i32 %old, ptr addrspace(1) %p, align 4
  ret void
}
declare i32 @air.get_num_mip_levels_texture_2d_array(ptr addrspace(1))
declare <4 x i32> @air.atomic_fetch_min_explicit_texture_2d_array.u.v4i32(ptr addrspace(1), <2 x i32>, i32, <4 x i32>, i32, i32)
!air.kernel = !{!0, !20}
!air.version = !{!9}
!air.language_version = !{!10}
!0 = !{ptr @heap_levels, !1, !2}
!20 = !{ptr @heap_atomic_min, !1, !2}
!1 = !{}
!2 = !{!3, !7, !8}
!3 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !4, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"T", !"air.arg_name", !"r"}
!4 = !{i32 0, i32 8, i32 0, !"texture2d_array<uint, read_write>", !"t", !"air.indirect_argument", !5}
!5 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d_array<uint, read_write>", !"air.arg_name", !"t"}
!7 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"dst"}
!8 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!9 = !{i32 2, i32 8, i32 0}
!10 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// [`KERNELS`], assembled; `None` where `llvm-as` is missing.
fn kernels() -> Option<Vec<u8>> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "m2v-heap-levels-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("scratch");
    let ll = dir.join("k.ll");
    std::fs::write(&ll, format!("{HEADER}{KERNELS}")).expect("write");
    let r = llvm_assemble(&ll);
    let _ = std::fs::remove_dir_all(&dir);
    match r {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the kernels: {why}"),
    }
}

/// The heap classes `entry` of `bc` declares on every profile the identity domains derive, each
/// as its access, dimension, whether it is arrayed, numeric type and format class; every such
/// compile passes L3.
fn classes(bc: &[u8], entry: &str) -> Vec<(String, Classes)> {
    let profiles = identity_profiles();
    assert!(
        !profiles.is_empty(),
        "no profile the identity domains derive"
    );
    let mut out = Vec::new();
    for (stem, p) in profiles {
        let (a, _, _) =
            compile_kept(bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: L3: {e}"));
        let linked = link(&[&a], &LinkInputs::standalone(), &p)
            .unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
        let mut got: Classes = linked
            .table
            .bindings
            .keys()
            .filter_map(|k| match k.kind {
                ResourceKind::Heap(HandleClass::Image(c)) => {
                    Some((c.access, c.dim, c.arrayed, c.sampled_type, c.format))
                }
                _ => None,
            })
            .collect();
        got.sort();
        out.push((stem, got));
    }
    out
}

type Classes = Vec<(ImageAccess, ImageDim, bool, SampledType, StorageFormatClass)>;

/// The level count of a storage group is the sampled view's: the kernel declares the formatless
/// storage class of its `uint` array texture, and the sampled class of that shape beside it.
#[test]
fn a_heap_storage_textures_level_count_reads_its_sampled_view() {
    let Some(bc) = kernels() else {
        return;
    };
    let want = |access, format| (access, ImageDim::D2, true, SampledType::Float, format);
    for (stem, got) in classes(&bc, "heap_levels") {
        assert!(
            got.contains(&want(ImageAccess::Storage, StorageFormatClass::Unknown)),
            "{stem}: {got:?}"
        );
        assert!(
            got.contains(&want(ImageAccess::Sampled, StorageFormatClass::NotStorage)),
            "{stem}: {got:?}"
        );
    }
}

/// A texture atomic on a heap texture is the `R32ui` class of its shape.
#[test]
fn a_heap_texture_atomic_is_the_r32_class_of_its_shape() {
    let Some(bc) = kernels() else {
        return;
    };
    let atomic = (
        ImageAccess::Storage,
        ImageDim::D2,
        true,
        SampledType::Uint,
        StorageFormatClass::Format(vk::Format::R32_UINT),
    );
    for (stem, got) in classes(&bc, "heap_atomic_min") {
        assert!(got.contains(&atomic), "{stem}: {got:?}");
    }
}
