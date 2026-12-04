//! An argument buffer's `read_write` texture updated by a texture atomic
//! (`atomic_fetch_min_explicit`, `atomic_fetch_max_explicit`).
//!
//! A texture atomic's group is the `R32ui` (or, for an `int` texture, `R32i`) class of its shape,
//! an element of the same set-1 storage array as the formatless class, because a Vulkan image
//! atomic needs the declared format (VUID-StandaloneSpirv-OpImageTexelPointer-04658) and Metal's
//! atomics take an `R32Uint` or `R32Sint` texture. No GPU is used; `llvm-as` assembles the
//! kernels, and without it the tests skip visibly.

use std::sync::atomic::{AtomicU64, Ordering};

use super::engine_word_phases::identity_profiles;
use crate::pipeline::link::{link, LinkInputs};
use crate::pipeline::sym::{
    HandleClass, ImageAccess, ImageDim, ResourceKind, SampledType, StorageFormatClass,
};
use crate::pipeline::testing::{compile_kept, link_and_validate, llvm_assemble, AssembleError};
use crate::spv::Op;
use crate::vk;

const HEADER: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\ntarget triple = \"air64_v28-apple-macosx26.0.0\"\n\n";

/// The kernels over the `texture2d_array<T, read_write>` argument buffer 0 holds, for `T` `uint`
/// (`sign` `u`) or `int` (`s`): `heap_atomic_min_<sign>` and `heap_atomic_max_<sign>` take the
/// minimum and the maximum of texel `(gid, 0)` of layer 0 and `gid`, and store the old texel at
/// buffer 1's `gid`.
fn kernels_text(sign: char) -> String {
    let ty = match sign {
        'u' => "uint",
        _ => "int",
    };
    let entry = |op: &str| {
        format!(
            r#"define void @heap_atomic_{op}_{sign}(ptr addrspace(2) %r, ptr addrspace(1) %dst, i32 %gid) {{
  %pt = getelementptr inbounds %struct.T, ptr addrspace(2) %r, i64 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  %c = insertelement <2 x i32> zeroinitializer, i32 %gid, i64 0
  %v = insertelement <4 x i32> zeroinitializer, i32 %gid, i64 0
  %o = call <4 x i32> @air.atomic_fetch_{op}_explicit_texture_2d_array.{sign}.v4i32(ptr addrspace(1) %t, <2 x i32> %c, i32 0, <4 x i32> %v, i32 0, i32 3)
  %old = extractelement <4 x i32> %o, i64 0
  %p = getelementptr inbounds i32, ptr addrspace(1) %dst, i32 %gid
  store i32 %old, ptr addrspace(1) %p, align 4
  ret void
}}
declare <4 x i32> @air.atomic_fetch_{op}_explicit_texture_2d_array.{sign}.v4i32(ptr addrspace(1), <2 x i32>, i32, <4 x i32>, i32, i32)
"#
        )
    };
    format!(
        r#"%struct.T = type {{ ptr addrspace(1) }}
{min}{max}!air.kernel = !{{!20, !21}}
!air.version = !{{!9}}
!air.language_version = !{{!10}}
!20 = !{{ptr @heap_atomic_min_{sign}, !1, !2}}
!21 = !{{ptr @heap_atomic_max_{sign}, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !7, !8}}
!3 = !{{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !4, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"T", !"air.arg_name", !"r"}}
!4 = !{{i32 0, i32 8, i32 0, !"texture2d_array<{ty}, read_write>", !"t", !"air.indirect_argument", !5}}
!5 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d_array<{ty}, read_write>", !"air.arg_name", !"t"}}
!7 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"{ty}", !"air.arg_name", !"dst"}}
!8 = !{{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}}
!9 = !{{i32 2, i32 8, i32 0}}
!10 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#,
        min = entry("min"),
        max = entry("max"),
        sign = sign,
        ty = ty,
    )
}

/// The kernels of `sign`, assembled; `None` where `llvm-as` is missing.
fn kernels(sign: char) -> Option<Vec<u8>> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "m2v-heap-atomics-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("scratch");
    let ll = dir.join("k.ll");
    std::fs::write(&ll, format!("{HEADER}{}", kernels_text(sign))).expect("write");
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

/// What `entry` of `bc` compiles to on every profile the identity domains derive: the heap
/// classes it declares, each as its access, dimension, whether it is arrayed, numeric type and
/// format class, and the number of `op` instructions of its module; every such compile passes L3.
fn compiled(bc: &[u8], entry: &str, op: Op) -> Vec<(String, Classes, usize)> {
    let profiles = identity_profiles();
    assert!(
        !profiles.is_empty(),
        "no profile the identity domains derive"
    );
    let mut out = Vec::new();
    for (stem, p) in profiles {
        let (a, _, _) =
            compile_kept(bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
        let (_, words) =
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
        let mut count = 0;
        let mut at = 5;
        while at < words.len() {
            let n = (words[at] >> 16) as usize;
            assert!(n > 0, "{stem}: a zero-length instruction");
            if words[at] & 0xffff == op as u32 {
                count += 1;
            }
            at += n;
        }
        out.push((stem, got, count));
    }
    out
}

type Classes = Vec<(ImageAccess, ImageDim, bool, SampledType, StorageFormatClass)>;

/// A texture atomic on a heap texture is an atomic of its texel type on the `R32ui` (`uint`) or
/// `R32i` (`int`) class of its shape: on every profile the identity domains derive, the min and
/// max kernels of each declare that class and hold one `OpAtomic{U,S}{Min,Max}` of the matching
/// signedness and none of the other.
#[test]
fn a_heap_texture_atomic_is_the_r32_class_of_its_shape_and_its_signs_op() {
    for (sign, texel, format, min, max, other_min, other_max) in [
        (
            'u',
            SampledType::Uint,
            vk::Format::R32_UINT,
            Op::AtomicUMin,
            Op::AtomicUMax,
            Op::AtomicSMin,
            Op::AtomicSMax,
        ),
        (
            's',
            SampledType::Sint,
            vk::Format::R32_SINT,
            Op::AtomicSMin,
            Op::AtomicSMax,
            Op::AtomicUMin,
            Op::AtomicUMax,
        ),
    ] {
        let Some(bc) = kernels(sign) else {
            return;
        };
        let class = (
            ImageAccess::Storage,
            ImageDim::D2,
            true,
            texel,
            StorageFormatClass::Format(format),
        );
        for (entry, op, other) in [
            (format!("heap_atomic_min_{sign}"), min, other_min),
            (format!("heap_atomic_max_{sign}"), max, other_max),
        ] {
            for (stem, got, count) in compiled(&bc, &entry, op) {
                assert!(got.contains(&class), "{stem}: {entry}: {got:?}");
                assert_eq!(count, 1, "{stem}: {entry}: {op:?}");
            }
            for (stem, _, count) in compiled(&bc, &entry, other) {
                assert_eq!(count, 0, "{stem}: {entry}: {other:?}");
            }
        }
    }
}
