//! A visible function with the Metal shader converter's ray-generation signature compiles as a
//! kernel entry (`AirAbi::ray_generation`): `void` of five `constant` pointers and a `uint3`, each
//! pointer a read `[[buffer(n)]]` at its own index and the `uint3` the thread's position in the
//! grid. Any other visible function is still no stage. The module's `!air.function_groups` list and
//! a visible input's `air.arg_unused`, which the converter writes, decode.
//!
//! A ray-generation function calls its closest-hit and miss functions through the visible function
//! table its dispatch argument holds, at the table's device address (`docs/RESOURCE-ID.md`): the
//! call is a switch over the linked functions of the call's type, by the entry's handle word
//! (`access::function_table`'s direct read). The CPU interpreter runs one.
//!
//! Its intersection function table may hold the converter's any-hit functions, which return
//! `{i1, i1}` in an order of accept and continue that is not known: one that returns the constant
//! `{true, true}` commits the candidate, one that returns `{false, false}` ends the search
//! (`OpRayQueryTerminateKHR`), and any other result is refused naming the unknown order
//! (`air::canon::any_hit`). The interpreter traces no ray, so those are compiled and validated
//! here, and run on a device by the measurement plan. No GPU is used;
//! `llvm-as` assembles the modules, and without it the tests skip visibly.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::bind::FunctionTableWords;
use crate::budget::Budget;
use crate::device::{Device, DeviceDescription};
use crate::error::{DescriptorError, Error};
use crate::library::FunctionConstantValues;
use crate::library::Library;
use crate::lower::select::LowerInputs;
use crate::pipeline::compile::LinkedSource;
use crate::pipeline::interface::PushLoc;
use crate::pipeline::sym::{PushField, ResourceKind, ResourceSlot, Stage};
use crate::pipeline::testing::{
    link_and_validate, llvm_assemble, profile, typed_module_linked_with, AssembleError,
};
use crate::pipeline::{ComputePipelineDescriptor, FunctionDescriptor, StageSource};
use crate::spirv::interp::{run, Buffer, Config, Resources};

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
    assemble("raygen", MODULE)
}

/// `text` (after [`HEADER`]) assembled; `None` where `llvm-as` is missing.
fn assemble(tag: &str, text: &str) -> Option<Vec<u8>> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "m2v-raygen-{}-{}-{tag}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("scratch");
    let ll = dir.join("k.ll");
    std::fs::write(&ll, format!("{HEADER}{text}")).expect("write");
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

/// A ray-generation function that calls through the visible function table its dispatch argument
/// (parameter 4) holds at byte 0: thread `t` calls entry `t & 1` with `t` and the output pointer the
/// dispatch argument holds at byte 8.
const CALLER: &str = r#"define void @trace(ptr addrspace(2) %0, ptr addrspace(2) %1, ptr addrspace(2) %2, ptr addrspace(2) %3, ptr addrspace(2) %4, <3 x i32> %5) {
  %vft = load ptr addrspace(1), ptr addrspace(2) %4, align 8
  %op = getelementptr i8, ptr addrspace(2) %4, i64 8
  %out = load ptr addrspace(1), ptr addrspace(2) %op, align 8
  %t = extractelement <3 x i32> %5, i64 0
  %e = and i32 %t, 1
  %fp = call ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1) %vft, i32 %e)
  call void %fp(i32 %t, ptr addrspace(1) %out)
  ret void
}
declare ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1), i32)
!air.visible = !{!0}
!air.version = !{!8}
!air.language_version = !{!9}
!0 = !{ptr @trace, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7, !11}
!3 = !{i32 0, !"air.visible_input", !"air.arg_name", !"g"}
!4 = !{i32 1, !"air.visible_input", !"air.arg_name", !"l"}
!5 = !{i32 2, !"air.visible_input", !"air.arg_name", !"r"}
!6 = !{i32 3, !"air.visible_input", !"air.arg_name", !"s"}
!7 = !{i32 4, !"air.visible_input", !"air.arg_name", !"mtl_dispatch_rays_argument", !"air.arg_unused"}
!11 = !{i32 5, !"air.visible_input", !"air.arg_name", !"mtl_ray_index"}
!8 = !{i32 2, i32 6, i32 0}
!9 = !{!"Metal", i32 3, i32 1, i32 0}
"#;

/// The functions the table holds: `hit` stores `t + 100` and `miss` `t + 200` at `out[t]`.
const FUNCTIONS: &str = r#"define void @hit(i32 %t, ptr addrspace(1) %out) {
  %v = add i32 %t, 100
  %p = getelementptr i32, ptr addrspace(1) %out, i32 %t
  store i32 %v, ptr addrspace(1) %p, align 4
  ret void
}
define void @miss(i32 %t, ptr addrspace(1) %out) {
  %v = add i32 %t, 200
  %p = getelementptr i32, ptr addrspace(1) %out, i32 %t
  store i32 %v, ptr addrspace(1) %p, align 4
  ret void
}
!air.visible = !{!0, !4}
!air.version = !{!8}
!air.language_version = !{!9}
!0 = !{ptr @hit, !1, !2}
!1 = !{}
!2 = !{!3, !5}
!3 = !{i32 0, !"air.visible_input", !"air.arg_name", !"t"}
!5 = !{i32 1, !"air.visible_input", !"air.arg_name", !"out"}
!4 = !{ptr @miss, !1, !2}
!8 = !{i32 2, i32 6, i32 0}
!9 = !{!"Metal", i32 3, i32 1, i32 0}
"#;

/// The linked functions, in the table's order.
const LINKED: [&str; 2] = ["hit", "miss"];

/// Threads of the one threadgroup.
const N: u32 = 8;

/// Where the interpreter holds the table's words and the output.
const TABLE: u64 = 0x1_0000_0000;
const OUT: u64 = 0x2_0000_0000;

/// Thread `t` calls entry `t & 1` of the table the dispatch argument names: the table holds `hit`
/// then `miss`, so even threads store `t + 100` and odd ones `t + 200`. A table of size 0 at the
/// null address calls nothing, and the output keeps its bytes. The module passes L3 too.
#[test]
fn a_ray_generation_function_calls_through_its_dispatch_table() {
    let (Some(caller), Some(functions)) = (assemble("trace", CALLER), assemble("fns", FUNCTIONS))
    else {
        return;
    };
    let p = profile("lavapipe").expect("profile");
    let none = FunctionConstantValues::defaults();
    let sources: Vec<LinkedSource<'_>> = LINKED
        .iter()
        .map(|name| LinkedSource::new(name, &functions, &none))
        .collect();
    let (plan, m) = typed_module_linked_with(&caller, "trace", &p, &sources, &LowerInputs::new())
        .unwrap_or_else(|e| panic!("trace: {e}"));
    let a = crate::pipeline::compile::compile_bitcode_linked(
        &caller,
        crate::pipeline::compile::EntryRef::Name("trace"),
        (&none, &sources),
        &p,
        &LowerInputs::new(),
        &mut crate::pipeline::testing::meter(),
        crate::budget::SPIRV_WORDS,
    )
    .unwrap_or_else(|e| panic!("trace: {e}"));
    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("trace: L3: {e}"));
    let lib = Library::from_air(&functions).expect("library");
    let linked = LINKED
        .iter()
        .fold(crate::pipeline::LinkedFunctions::new(), |l, name| {
            l.with_function(lib.function(name).expect("function"))
        });
    let mut table = FunctionTableWords::new(2);
    for (i, name) in LINKED.iter().enumerate() {
        let f = crate::pipeline::LinkedFunction::new(lib.function(name).expect("function"));
        let handle = linked.function_handle(&f).expect("a handle");
        assert!(table.set(i as u32, Some(handle)));
    }
    let run_with = |table_address: u64| -> Vec<u32> {
        let mut argument = table_address.to_le_bytes().to_vec();
        argument.extend_from_slice(&OUT.to_le_bytes());
        let slot = |index| ResourceSlot {
            stage: Stage::Kernel,
            kind: ResourceKind::Buffer,
            index,
        };
        let mut buffers: Vec<Buffer> = (0..4)
            .map(|i| Buffer {
                slot: Some(slot(i)),
                address: None,
                bytes: vec![0; 8],
            })
            .collect();
        buffers.extend([
            Buffer {
                slot: Some(slot(4)),
                address: None,
                bytes: argument,
            },
            Buffer {
                slot: None,
                address: Some(TABLE),
                bytes: table.to_bytes(),
            },
            Buffer {
                slot: None,
                address: Some(OUT),
                bytes: vec![0xA5; N as usize * 4],
            },
        ]);
        for f in &plan.push.fields {
            match (f.field, f.loc) {
                (
                    PushField::SlotBindOffset(_) | PushField::DispatchRegion,
                    PushLoc::Push { .. },
                ) => {}
                (field, _) if super::identity_harness::fills(field) => {}
                other => panic!("trace: unexpected push field {other:?}"),
            }
        }
        let push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
        let spec =
            std::collections::BTreeMap::from(crate::pipeline::threadgroup_constants([N, 1, 1]));
        let res = Resources {
            buffers,
            push,
            spec,
        };
        let res = super::identity_harness::bind_plan(&plan, res, &Default::default());
        let res = super::identity_harness::with_zero(&plan, res);
        let cfg = Config {
            workgroups: [1, 1, 1],
            ..Config::default()
        };
        let out = run(&m, &cfg, res).unwrap_or_else(|e| panic!("trace: {e:?}"));
        // The output is the seventh buffer: the harness appends its own after the given ones.
        let bytes = out.buffers.get(6).cloned().expect("the output");
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    };
    let want: Vec<u32> = (0..N)
        .map(|t| t + if t & 1 == 0 { 100 } else { 200 })
        .collect();
    assert_eq!(run_with(TABLE), want);
    // The null table: no entry, so no call, and the output as it was.
    assert_eq!(run_with(0), vec![0xA5A5_A5A5; N as usize]);
}

/// A ray-generation function that traces one ray per thread through the acceleration structure
/// and the intersection function table its dispatch argument holds (bytes 0 and 8), storing the
/// intersection's type at `out[t]`, `out` at byte 16.
const TRACER: &str = r#"define void @tracer(ptr addrspace(2) %0, ptr addrspace(2) %1, ptr addrspace(2) %2, ptr addrspace(2) %3, ptr addrspace(2) %4, <3 x i32> %5) {
  %as = load ptr addrspace(1), ptr addrspace(2) %4, align 8
  %tp = getelementptr i8, ptr addrspace(2) %4, i64 8
  %ift = load ptr addrspace(1), ptr addrspace(2) %tp, align 8
  %op = getelementptr i8, ptr addrspace(2) %4, i64 16
  %out = load ptr addrspace(1), ptr addrspace(2) %op, align 8
  %t = extractelement <3 x i32> %5, i64 0
  %x = uitofp i32 %t to float
  %o = insertelement <3 x float> <float 0.0, float 0.0, float -1.0>, float %x, i64 0
  %r = call { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.intersect.instancing.triangle_data.world_space_data(<3 x float> %o, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0, float 100.0, ptr addrspace(1) %as, i32 255, ptr addrspace(1) %ift, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 -1, i32 -1, i32 0, i1 false, i1 false)
  %ty = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } %r, 0
  %p = getelementptr i32, ptr addrspace(1) %out, i32 %t
  store i32 %ty, ptr addrspace(1) %p, align 4
  ret void
}
declare { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.intersect.instancing.triangle_data.world_space_data(<3 x float>, <3 x float>, float, float, ptr addrspace(1), i32, ptr addrspace(1), ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1)
!air.visible = !{!0}
!air.version = !{!8}
!air.language_version = !{!9}
!0 = !{ptr @tracer, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7, !11}
!3 = !{i32 0, !"air.visible_input", !"air.arg_name", !"g"}
!4 = !{i32 1, !"air.visible_input", !"air.arg_name", !"l"}
!5 = !{i32 2, !"air.visible_input", !"air.arg_name", !"r"}
!6 = !{i32 3, !"air.visible_input", !"air.arg_name", !"s"}
!7 = !{i32 4, !"air.visible_input", !"air.arg_name", !"mtl_dispatch_rays_argument", !"air.arg_unused"}
!11 = !{i32 5, !"air.visible_input", !"air.arg_name", !"mtl_ray_index"}
!8 = !{i32 2, i32 6, i32 0}
!9 = !{!"Metal", i32 3, i32 1, i32 0}
"#;

/// Any-hit functions of the converter's return type: each result the rule names, and a computed
/// one.
const ANY_HITS: &str = r#"define { i1, i1 } @ah_accept(i32 %x) {
  ret { i1, i1 } { i1 true, i1 true }
}
define { i1, i1 } @ah_end(i32 %x) {
  ret { i1, i1 } { i1 false, i1 false }
}
define { i1, i1 } @ah_mixed(i32 %x) {
  ret { i1, i1 } { i1 true, i1 false }
}
define { i1, i1 } @ah_computed(i32 %x) {
  %b = icmp ne i32 %x, 0
  %r = insertvalue { i1, i1 } { i1 true, i1 true }, i1 %b, 0
  ret { i1, i1 } %r
}
!air.visible = !{!0, !4, !5, !6}
!air.version = !{!8}
!air.language_version = !{!9}
!0 = !{ptr @ah_accept, !10, !2}
!4 = !{ptr @ah_end, !10, !2}
!5 = !{ptr @ah_mixed, !10, !2}
!6 = !{ptr @ah_computed, !10, !2}
!10 = !{!12}
!12 = !{!"air.visible_output"}
!2 = !{!3}
!3 = !{i32 0, !"air.visible_input", !"air.arg_name", !"x"}
!8 = !{i32 2, i32 6, i32 0}
!9 = !{!"Metal", i32 3, i32 1, i32 0}
"#;

/// [`TRACER`] compiled on every committed profile that traces rays, with the any-hit functions
/// `names` of [`ANY_HITS`] linked: each profile's stem and its result.
fn traced(names: &[&str]) -> Option<Vec<(String, Result<Vec<u32>, Error>)>> {
    let (Some(tracer), Some(any_hits)) = (assemble("tracer", TRACER), assemble("ah", ANY_HITS))
    else {
        return None;
    };
    let none = FunctionConstantValues::defaults();
    let sources: Vec<LinkedSource<'_>> = names
        .iter()
        .map(|name| LinkedSource::new(name, &any_hits, &none))
        .collect();
    let mut out = Vec::new();
    for (stem, p) in crate::spirv::testing::committed_profiles().expect("profiles") {
        let enabled = &p.fields().enabled.features;
        let traces = [
            crate::device::requirements::VkFeature::RayQuery,
            crate::device::requirements::VkFeature::AccelerationStructure,
            crate::device::requirements::VkFeature::BufferDeviceAddress,
        ]
        .iter()
        .all(|f| enabled.contains(f));
        if !traces {
            continue;
        }
        let r = crate::pipeline::compile::compile_bitcode_linked(
            &tracer,
            crate::pipeline::compile::EntryRef::Name("tracer"),
            (&none, &sources),
            &p,
            &LowerInputs::new(),
            &mut crate::pipeline::testing::meter(),
            crate::budget::SPIRV_WORDS,
        )
        .map(|a| {
            let (_, words) =
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
            words
        });
        out.push((stem, r));
    }
    assert!(!out.is_empty(), "no committed profile traces rays");
    Some(out)
}

/// Whether module `words` holds an instruction of opcode `op`.
fn holds(words: &[u32], op: u32) -> bool {
    // The header is five words; each instruction's first word is its count and opcode.
    let mut at = 5;
    while let Some(&w) = words.get(at) {
        if w & 0xffff == op {
            return true;
        }
        at += (w >> 16).max(1) as usize;
    }
    false
}

/// `OpRayQueryTerminateKHR`.
const TERMINATE: u32 = 4474;

/// An any-hit function that returns the constant `{true, true}` (accept, continue), or
/// `{false, false}` (reject, end), means the same under either order of the pair: a table that may
/// hold them translates on every profile that traces rays and passes L3, and only the second
/// ends the search (`OpRayQueryTerminateKHR`).
#[test]
fn constant_any_hit_results_either_order_reads_alike_translate() {
    let Some(both) = traced(&["ah_accept", "ah_end"]) else {
        return;
    };
    for (stem, r) in both {
        let words = r.unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert!(holds(&words, TERMINATE), "{stem}: no terminate");
    }
    let Some(accept) = traced(&["ah_accept"]) else {
        return;
    };
    for (stem, r) in accept {
        let words = r.unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert!(
            !holds(&words, TERMINATE),
            "{stem}: a terminate with nothing to end"
        );
    }
}

/// Any other any-hit result, a constant whose meaning the order decides (`{true, false}`) or a
/// computed one, is refused as an intersection function table, not implemented, naming the
/// function and the unknown order: never translated under a guessed order.
#[test]
fn an_any_hit_result_the_order_decides_is_refused() {
    for name in ["ah_mixed", "ah_computed"] {
        let Some(results) = traced(&["ah_accept", name]) else {
            return;
        };
        for (stem, r) in results {
            match r {
                Err(Error::Unsupported(u)) => {
                    assert_eq!(u.feature, crate::error::Feature::IntersectionFunctionTable);
                    let named = u
                        .symbol
                        .as_ref()
                        .map(ToString::to_string)
                        .unwrap_or_default();
                    assert!(named.contains(name), "{stem}: {named}");
                    assert!(
                        named.contains("order of accept and continue is not known"),
                        "{stem}: {named}"
                    );
                }
                other => panic!("{stem}: {name}: {:?}", other.map(|_| ())),
            }
        }
    }
}
