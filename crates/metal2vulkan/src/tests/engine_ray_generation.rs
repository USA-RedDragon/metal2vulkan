//! A visible function with the Metal shader converter's ray-generation signature compiles as a
//! kernel entry (`AirAbi::ray_generation`): `void` of five `constant` pointers and a `uint3`, each
//! pointer a read `[[buffer(n)]]` at its own index and the `uint3` the thread's position in the
//! grid. Any other visible function is still no stage. The module's `!air.function_groups` list and
//! a visible input's `air.arg_unused`, which the converter writes, decode. No GPU is used; `llvm-as`
//! assembles the modules, and without it the tests skip visibly.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::budget::Budget;
use crate::device::{Device, DeviceDescription};
use crate::error::{DescriptorError, Error};
use crate::library::Library;
use crate::pipeline::testing::{llvm_assemble, AssembleError};
use crate::pipeline::{ComputePipelineDescriptor, FunctionDescriptor, StageSource};

const HEADER: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\ntarget triple = \"air64-apple-macosx14.0.0\"\n\n";

/// `raygen` has the converter's ray-generation signature and reads word 0 of its fifth buffer (the
/// dispatch argument, declared unused, as the converter declares it) into nothing it keeps; `other`
/// is a visible function of another signature (one `uint`).
const MODULE: &str = r#"define void @raygen(ptr addrspace(2) %0, ptr addrspace(2) %1, ptr addrspace(2) %2, ptr addrspace(2) %3, ptr addrspace(2) %4, <3 x i32> %5) {
  %w = load volatile i32, ptr addrspace(2) %4, align 4
  ret void
}
define i32 @other(i32 %x) {
  ret i32 %x
}
!air.visible = !{!0, !10}
!air.version = !{!8}
!air.language_version = !{!9}
!air.function_groups = !{!20, !21}
!0 = !{ptr @raygen, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7, !11}
!3 = !{i32 0, !"air.visible_input", !"air.arg_type_name", !"struct.top_level_global_ab", !"air.arg_name", !"g"}
!4 = !{i32 1, !"air.visible_input", !"air.arg_type_name", !"struct.top_level_local_ab", !"air.arg_name", !"l"}
!5 = !{i32 2, !"air.visible_input", !"air.arg_type_name", !"struct.res_desc_heap_ab", !"air.arg_name", !"r"}
!6 = !{i32 3, !"air.visible_input", !"air.arg_type_name", !"struct.smp_desc_heap_ab", !"air.arg_name", !"s"}
!7 = !{i32 4, !"air.visible_input", !"air.arg_type_name", !"RaygenMetadataAB", !"air.arg_name", !"mtl_dispatch_rays_argument", !"air.arg_unused"}
!11 = !{i32 5, !"air.visible_input", !"air.arg_type_name", !"uint3", !"air.arg_name", !"mtl_ray_index", !"air.arg_unused"}
!8 = !{i32 2, i32 6, i32 0}
!9 = !{!"Metal", i32 3, i32 1, i32 0}
!10 = !{ptr @other, !12, !13}
!12 = !{!14}
!14 = !{!"air.visible_output", !"air.arg_type_name", !"uint"}
!13 = !{!15}
!15 = !{i32 0, !"air.visible_input", !"air.arg_type_name", !"uint", !"air.arg_name", !"x"}
!20 = !{!"air.function_group", !"closestHit"}
!21 = !{!"air.function_group", !"miss"}
"#;

/// [`MODULE`], assembled; `None` where `llvm-as` is missing.
fn module() -> Option<Vec<u8>> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "m2v-raygen-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("scratch");
    let ll = dir.join("k.ll");
    std::fs::write(&ll, format!("{HEADER}{MODULE}")).expect("write");
    let r = llvm_assemble(&ll);
    let _ = std::fs::remove_dir_all(&dir);
    match r {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the module: {why}"),
    }
}

/// The device of committed profile `stem`.
fn device(stem: &str) -> Device {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../metal2vulkan-validation/profiles/{stem}.json"));
    let text = std::fs::read_to_string(path).expect("profile");
    let description = DeviceDescription::from_khronos_json(&text, None).expect("description");
    Device::from_queries(description).expect("device")
}

/// `entry` of `bc` as a compute pipeline on lavapipe.
fn compute(bc: &[u8], entry: &str) -> Result<crate::pipeline::ComputePipeline, Error> {
    let lib = Library::from_air(bc).expect("library");
    let f = lib.function(entry).expect("entry");
    let d = ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(f)));
    device("lavapipe").compile_compute_pipeline(&d, &Budget::standard())
}

/// The ray-generation function compiles as a compute pipeline; the module's function groups and
/// its inputs' `air.arg_unused` decode.
#[test]
fn a_ray_generation_function_compiles_as_a_kernel() {
    let Some(bc) = module() else {
        return;
    };
    compute(&bc, "raygen").unwrap_or_else(|e| panic!("raygen: {e}"));
}

/// A visible function of any other signature is no stage: `EntryNotFound`, as before.
#[test]
fn another_visible_function_is_no_stage() {
    let Some(bc) = module() else {
        return;
    };
    match compute(&bc, "other") {
        Err(Error::InvalidDescriptor(DescriptorError::EntryNotFound { .. })) => {}
        other => panic!("{:?}", other.map(|_| ())),
    }
}
