//! A texture read or written through a descriptor heap whose address an argument buffer without
//! a layout holds.
//!
//! In modules Apple's Metal shader converter 3.0.0 wrote, a function's argument buffers are
//! `air.indirect_buffer`s with an empty `air.struct_type_info`, and the first word of the top-level
//! one is the address of an array of 24-byte descriptors `{ buffer address, texture, metadata }`;
//! a texture is the second word of a descriptor at an index the program computes. The kernels here
//! are written by hand in that form (the owned fixture `kernel_converter_descriptor_heap` holds the
//! read and the write). No layout names the member, so the handle is a heap handle whose access is
//! the one its operations state. A described layout, a plain buffer, a merged address, a second
//! load and a sampler stay refused. `llvm-as` assembles the kernels; without it the tests skip
//! visibly.

use std::sync::atomic::{AtomicU64, Ordering};

use super::engine_handles::uses;
use crate::error::{Error, Feature};
use crate::pipeline::link::{link, LinkInputs};
use crate::pipeline::sym::{HandleClass, ImageAccess, ResourceKind, SlotClass};
use crate::pipeline::testing::{
    compile, fixtures_dir, link_and_validate, llvm_assemble, profile, AssembleError,
};
use crate::spirv::testing::committed_profiles;

fn assembled(name: &str, r: Result<Vec<u8>, AssembleError>) -> Option<Vec<u8>> {
    match r {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {name}: {why}"),
    }
}

fn fixture() -> Option<Vec<u8>> {
    let path = fixtures_dir().join("kernel_converter_descriptor_heap.ll");
    assembled("kernel_converter_descriptor_heap", llvm_assemble(&path))
}

/// The kernel `k` over `body`, the top-level argument buffer `%top` at parameter 1 with
/// `air.struct_type_info` `layout` and argument type `top_type`, `%out` a float buffer, `%index`
/// the thread's position, and `%desc` an argument buffer whose layout is one texture member.
fn kernel(name: &str, body: &str, layout: &str, top_type: &str) -> Option<Vec<u8>> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let text = format!(
        r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-macosx14.0.0"
%struct__desc = type {{ ptr addrspace(1), ptr addrspace(1), i64 }}
define void @k(i32 %index32, {top_type} %top, ptr addrspace(1) %out, i32 %odd, ptr addrspace(2) %desc) {{
  %index = zext i32 %index32 to i64
{body}
  ret void
}}
declare ptr addrspace(2) @air.get_read_sampler()
declare {{ <4 x float>, i8 }} @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)
declare void @air.write_texture_2d.v4f32(ptr addrspace(1), <2 x i32>, <4 x float>, i32, i32)
declare <4 x i32> @air.atomic_fetch_add_explicit_texture_2d.u.v4i32(ptr addrspace(1), <2 x i32>, <2 x i32>, <4 x i32>, i32, i32)
declare i32 @air.get_width_texture_2d(ptr addrspace(1), i32)
declare {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)
!air.kernel = !{{!0}}
!air.version = !{{!10}}
!air.language_version = !{{!11}}
!0 = !{{ptr @k, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4, !5, !6, !7}}
!3 = !{{i32 0, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"index32"}}
!4 = {layout}
!5 = !{{i32 2, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}}
!6 = !{{i32 3, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"odd"}}
!7 = !{{i32 4, !"air.indirect_buffer", !"air.location_index", i32 5, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !21, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"struct.D", !"air.arg_name", !"desc"}}
!10 = !{{i32 2, i32 6, i32 0}}
!11 = !{{!"Metal", i32 3, i32 1, i32 0}}
!20 = !{{}}
!21 = !{{i32 0, i32 8, i32 0, !"texture2d<float>", !"t", !"air.indirect_argument", !23}}
!22 = !{{i32 0, i32 8, i32 0, !"ulong", !"u"}}
!23 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float>", !"air.arg_name", !"t"}}
"#
    );
    let dir = std::env::temp_dir().join(format!(
        "m2v-converter-heap-{}-{}-{name}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("scratch");
    let ll = dir.join("k.ll");
    std::fs::write(&ll, text).expect("write");
    let r = llvm_assemble(&ll);
    let _ = std::fs::remove_dir_all(&dir);
    assembled(name, r)
}

/// An argument buffer at parameter 1 with layout `!n` (`!20` empty, `!21` one texture member,
/// `!22` one `ulong` member).
fn argument_buffer(n: u32) -> String {
    format!(
        r#"!{{i32 1, !"air.indirect_buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !{n}, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"struct.top_level_global_ab", !"air.arg_name", !"top"}}"#
    )
}

/// A plain constant buffer of `ulong` at parameter 1.
const PLAIN_BUFFER: &str = r#"!{i32 1, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"ulong", !"air.arg_name", !"top"}"#;

/// The heap's address from `%top`'s first word, and descriptor `%index`'s texture word.
const HEAP_TEXTURE: &str = "  %heap = load ptr addrspace(2), ptr addrspace(2) %top, align 8
  %slot = getelementptr inbounds %struct__desc, ptr addrspace(2) %heap, i64 %index, i32 1
  %tex = load ptr addrspace(1), ptr addrspace(2) %slot, align 8";

/// A read of `%tex`'s texel (0, 0), its red stored to `%out[index]`.
const READ: &str = "  %smp = call ptr addrspace(2) @air.get_read_sampler()
  %texel = call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) %smp, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 1)
  %color = extractvalue { <4 x float>, i8 } %texel, 0
  %first = extractelement <4 x float> %color, i64 0
  %dst = getelementptr inbounds float, ptr addrspace(1) %out, i64 %index
  store float %first, ptr addrspace(1) %dst, align 4";

/// The heap texture's class on `p`, compiled: its heap image classes' accesses, and the uses of
/// the heap lookup by address.
fn heap_accesses(
    bc: &[u8],
    entry: &str,
    p: &crate::device::DeviceProfile,
) -> (Vec<ImageAccess>, u32) {
    let a = compile(bc, entry, p).unwrap_or_else(|e| panic!("{entry}: {e}"));
    link_and_validate(&a, p).unwrap_or_else(|e| panic!("{entry}: L3: {e}"));
    assert!(
        !a.interface
            .slots
            .keys()
            .any(|s| s.class == SlotClass::Texture),
        "{entry}: a texture slot"
    );
    let linked = link(&[&a], &LinkInputs::standalone(), p).unwrap_or_else(|e| panic!("{e}"));
    let accesses = (linked.table.bindings.keys())
        .filter_map(|k| match k.kind {
            ResourceKind::Heap(HandleClass::Image(c)) => Some(c.access),
            _ => None,
        })
        .collect();
    let lookups = ["", ".psb", ".psb_and_view"]
        .iter()
        .map(|q| uses(&a, &format!("access.handle.lookup{q}")))
        .sum();
    (accesses, lookups)
}

/// On every committed profile (all 15), the owned fixture's read and write, and the same read with
/// the argument buffer's layout absent, compile, link and validate as one heap lookup each, of a
/// sampled or a storage class, with no texture slot.
#[test]
fn a_texture_read_and_written_through_the_heap_is_a_heap_lookup() {
    let Some(bc) = fixture() else { return };
    let absent = argument_buffer(20).replace(r#", !"air.struct_type_info", !20"#, "");
    assert!(!absent.contains("struct_type_info"), "{absent}");
    let Some(absent) = kernel(
        "absent",
        &format!("{HEAP_TEXTURE}\n{READ}"),
        &absent,
        "ptr addrspace(2)",
    ) else {
        return;
    };
    let mut ran = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        for (bc, entry, want) in [
            (&bc, "heap_texture_read", ImageAccess::Sampled),
            (&bc, "heap_texture_write", ImageAccess::Storage),
            // The same read with the argument buffer's layout absent.
            (&absent, "k", ImageAccess::Sampled),
        ] {
            let (accesses, lookups) = heap_accesses(bc, entry, &p);
            assert_eq!(accesses, [want], "{stem}: {entry}");
            assert_eq!(lookups, 1, "{stem}: {entry}");
        }
        ran += 1;
    }
    assert_eq!(ran, 15, "the committed profiles");
}

/// The class a heap texture takes from its operations, on every committed profile (all 15): a
/// `read_write` read, a read that states `write` access, an atomic (even one whose stated access
/// operand is `read`), and a write after a read of the same handle are a storage image (one heap
/// class, one lookup), and a width query alone stays a sampled image. Where the profile lacks
/// formatless storage reads (`runtime-floor`), the three cases that read storage are refused
/// instead.
#[test]
fn a_heap_texture_takes_the_class_its_operations_state() {
    let write = "  call void @air.write_texture_2d.v4f32(ptr addrspace(1) %tex, <2 x i32> zeroinitializer, <4 x float> <float 1.0, float 0.5, float 0.25, float 0.125>, i32 0, i32 2)";
    let read_write = READ.replace(
        "zeroinitializer, i32 0, i32 1)",
        "zeroinitializer, i32 0, i32 3)",
    );
    assert_ne!(read_write, READ, "the read's access operand");
    // A read that is not a write, whose stated access is `write`.
    let write_access = READ.replace(
        "zeroinitializer, i32 0, i32 1)",
        "zeroinitializer, i32 0, i32 2)",
    );
    assert_ne!(write_access, READ, "the read's access operand");
    let atomic = "  %old = call <4 x i32> @air.atomic_fetch_add_explicit_texture_2d.u.v4i32(ptr addrspace(1) %tex, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, <4 x i32> <i32 1, i32 1, i32 1, i32 1>, i32 0, i32 1)";
    let query = "  %w = call i32 @air.get_width_texture_2d(ptr addrspace(1) %tex, i32 0)
  %wf = uitofp i32 %w to float
  %dst = getelementptr inbounds float, ptr addrspace(1) %out, i64 %index
  store float %wf, ptr addrspace(1) %dst, align 4";
    let empty = argument_buffer(20);
    let mut ran = 0;
    for (name, tail, want, reads_storage) in [
        ("a read_write read", read_write, ImageAccess::Storage, true),
        ("an atomic", atomic.to_string(), ImageAccess::Storage, false),
        ("a write access", write_access, ImageAccess::Storage, true),
        // The read comes first in the body; the later write makes the one group storage.
        (
            "a write after a read",
            format!("{READ}\n{write}"),
            ImageAccess::Storage,
            true,
        ),
        (
            "a query alone",
            query.to_string(),
            ImageAccess::Sampled,
            false,
        ),
    ] {
        let Some(bc) = kernel(
            name,
            &format!("{HEAP_TEXTURE}\n{tail}"),
            &empty,
            "ptr addrspace(2)",
        ) else {
            return;
        };
        for (stem, p) in committed_profiles().expect("profiles") {
            // The floor device cannot read a storage image without a format: a group that reads
            // one as storage is refused there, which a sampled class would not be.
            if stem == "runtime-floor" && reads_storage {
                match compile(&bc, "k", &p) {
                    Err(Error::Unsupported(u)) => {
                        assert_eq!(u.feature, Feature::ArgumentBufferTextures, "{stem}: {name}")
                    }
                    other => panic!("{stem}: {name}: {:?}", other.map(|_| ())),
                }
            } else {
                let (accesses, lookups) = heap_accesses(&bc, "k", &p);
                assert_eq!(accesses, [want], "{stem}: {name}");
                assert_eq!(lookups, 1, "{stem}: {name}");
            }
            ran += 1;
        }
    }
    assert_eq!(ran, 5 * 15, "five cases on the committed profiles");
}

/// What is not a texture of a layoutless argument buffer's heap stays refused, typed: an address
/// read past a described layout's members or from its `ulong` member, a heap address read from a
/// plain buffer, at a byte offset not a multiple of 8 or with alignment under 8, a texture word
/// loaded with alignment under 8, descriptors not 24 bytes apart, a `select` of two heap addresses
/// or of a heap texture and a described member's, a heap address read through a `select` of two
/// argument buffers, an address read from the heap's own memory, a descriptor word other than the
/// texture's, and a sampler loaded from the heap's texture word. Compiled on `nvidia-rtx50-linux`.
#[test]
fn what_no_layoutless_heap_names_stays_refused() {
    let described = argument_buffer(21);
    let empty = argument_buffer(20);
    let merged = "  %heap = load ptr addrspace(2), ptr addrspace(2) %top, align 8
  %second = getelementptr inbounds i8, ptr addrspace(2) %top, i64 8
  %heap2 = load ptr addrspace(2), ptr addrspace(2) %second, align 8
  %pick = icmp ne i32 %odd, 0
  %which = select i1 %pick, ptr addrspace(2) %heap, ptr addrspace(2) %heap2
  %slot = getelementptr inbounds %struct__desc, ptr addrspace(2) %which, i64 %index, i32 1
  %tex = load ptr addrspace(1), ptr addrspace(2) %slot, align 8";
    let twice = "  %outer = load ptr addrspace(2), ptr addrspace(2) %top, align 8
  %heap = load ptr addrspace(2), ptr addrspace(2) %outer, align 8
  %slot = getelementptr inbounds %struct__desc, ptr addrspace(2) %heap, i64 %index, i32 1
  %tex = load ptr addrspace(1), ptr addrspace(2) %slot, align 8";
    let sampler = format!(
        "{HEAP_TEXTURE}
  %smp = load ptr addrspace(2), ptr addrspace(2) %slot, align 8
  %cs = call {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) %smp, <2 x float> zeroinitializer, i1 true, <2 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)
  %c = extractvalue {{ <4 x float>, i8 }} %cs, 0
  %r = extractelement <4 x float> %c, i64 0
  %dst = getelementptr inbounds float, ptr addrspace(1) %out, i64 %index
  store float %r, ptr addrspace(1) %dst, align 4"
    );
    let past_end = "  %end = getelementptr inbounds i8, ptr addrspace(2) %top, i64 16
  %heap = load ptr addrspace(2), ptr addrspace(2) %end, align 8
  %slot = getelementptr inbounds %struct__desc, ptr addrspace(2) %heap, i64 %index, i32 1
  %tex = load ptr addrspace(1), ptr addrspace(2) %slot, align 8";
    let word0 = "  %heap = load ptr addrspace(2), ptr addrspace(2) %top, align 8
  %slot = getelementptr inbounds %struct__desc, ptr addrspace(2) %heap, i64 %index, i32 0
  %tex = load ptr addrspace(1), ptr addrspace(2) %slot, align 8";
    // The heap address read at `offset` with alignment `align`, the texture word at `tex_align`.
    let heap_at = |offset: u32, align: u32, tex_align: u32| {
        format!(
            "  %at = getelementptr inbounds i8, ptr addrspace(2) %top, i64 {offset}
  %heap = load ptr addrspace(2), ptr addrspace(2) %at, align {align}
  %slot = getelementptr inbounds %struct__desc, ptr addrspace(2) %heap, i64 %index, i32 1
  %tex = load ptr addrspace(1), ptr addrspace(2) %slot, align {tex_align}
{READ}"
        )
    };
    // Descriptors 16 bytes apart: byte 8 of each, but not of a 24-byte descriptor past the first.
    let stride16 = "  %heap = load ptr addrspace(2), ptr addrspace(2) %top, align 8
  %slot = getelementptr inbounds { i64, ptr addrspace(1) }, ptr addrspace(2) %heap, i64 %index, i32 1
  %tex = load ptr addrspace(1), ptr addrspace(2) %slot, align 8";
    let mixed = format!(
        "{HEAP_TEXTURE}
  %member = load ptr addrspace(1), ptr addrspace(2) %desc, align 8
  %pick = icmp ne i32 %odd, 0
  %either = select i1 %pick, ptr addrspace(1) %tex, ptr addrspace(1) %member
  %smp = call ptr addrspace(2) @air.get_read_sampler()
  %texel = call {{ <4 x float>, i8 }} @air.read_texture_2d.v4f32(ptr addrspace(1) %either, ptr addrspace(2) %smp, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 1)
  %color = extractvalue {{ <4 x float>, i8 }} %texel, 0
  %first = extractelement <4 x float> %color, i64 0
  %dst = getelementptr inbounds float, ptr addrspace(1) %out, i64 %index
  store float %first, ptr addrspace(1) %dst, align 4"
    );
    let either_buffer = "  %pick = icmp ne i32 %odd, 0
  %src = select i1 %pick, ptr addrspace(2) %top, ptr addrspace(2) %desc
  %heap = load ptr addrspace(2), ptr addrspace(2) %src, align 8
  %slot = getelementptr inbounds %struct__desc, ptr addrspace(2) %heap, i64 %index, i32 1
  %tex = load ptr addrspace(1), ptr addrspace(2) %slot, align 8";
    let ulong = argument_buffer(22);
    let p = profile("nvidia-rtx50-linux").expect("profile");
    // The described layout's one member is a texture, so reading an address from it is a handle
    // used as a pointer; the others have no member a layout names.
    for (name, body, layout, feature) in [
        (
            "past the described layout",
            format!("{past_end}\n{READ}"),
            described.as_str(),
            Feature::ArgumentBufferTextures,
        ),
        (
            "a described ulong member",
            format!("{HEAP_TEXTURE}\n{READ}"),
            ulong.as_str(),
            Feature::ArgumentBufferTextures,
        ),
        (
            "descriptor word 0",
            format!("{word0}\n{READ}"),
            empty.as_str(),
            Feature::ArgumentBufferTextures,
        ),
        (
            "a heap address 4-byte aligned",
            heap_at(8, 4, 8),
            empty.as_str(),
            Feature::ArgumentBufferTextures,
        ),
        (
            "a heap address at byte 4",
            heap_at(4, 8, 8),
            empty.as_str(),
            Feature::ArgumentBufferTextures,
        ),
        (
            "a texture word 4-byte aligned",
            heap_at(0, 8, 4),
            empty.as_str(),
            Feature::ArgumentBufferTextures,
        ),
        (
            "descriptors 16 bytes apart",
            format!("{stride16}\n{READ}"),
            empty.as_str(),
            Feature::ArgumentBufferTextures,
        ),
        (
            "a heap texture and a described member merged",
            mixed.clone(),
            empty.as_str(),
            Feature::ArgumentBufferTextures,
        ),
        (
            "described",
            format!("{HEAP_TEXTURE}\n{READ}"),
            described.as_str(),
            Feature::HandleAsPointer,
        ),
        (
            "plain",
            format!("{HEAP_TEXTURE}\n{READ}"),
            PLAIN_BUFFER,
            Feature::ArgumentBufferTextures,
        ),
        (
            "a heap address read from either of two argument buffers",
            format!("{either_buffer}\n{READ}"),
            empty.as_str(),
            Feature::ArgumentBufferTextures,
        ),
        (
            "merged",
            format!("{merged}\n{READ}"),
            empty.as_str(),
            Feature::ArgumentBufferTextures,
        ),
        (
            "twice",
            format!("{twice}\n{READ}"),
            empty.as_str(),
            Feature::ArgumentBufferTextures,
        ),
        (
            "sampler",
            sampler.clone(),
            empty.as_str(),
            Feature::ArgumentBufferTextures,
        ),
    ] {
        let Some(bc) = kernel(name, &body, layout, "ptr addrspace(2)") else {
            return;
        };
        match compile(&bc, "k", &p) {
            Err(Error::Unsupported(u)) => assert_eq!(u.feature, feature, "{name}: {u:?}"),
            other => panic!(
                "{name}: expected a typed refusal, got {:?}",
                other.map(|_| ())
            ),
        }
    }
}

/// A described layout of two adjacent texture members at bytes 0 and 8 (`first` and `second`: the
/// `air.sample` or `air.write` access of each), as the top-level argument buffer's metadata.
fn two_members(first: &str, second: &str) -> String {
    let ty = |a: &str| match a {
        "write" => "texture2d<float, write>",
        _ => "texture2d<float>",
    };
    format!(
        r#"!{{i32 1, !"air.indirect_buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !30, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"struct.top_level_global_ab", !"air.arg_name", !"top"}}
!30 = !{{i32 0, i32 8, i32 0, !"{a}", !"a", !"air.indirect_argument", !31, i32 8, i32 8, i32 0, !"{b}", !"b", !"air.indirect_argument", !32}}
!31 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.{first}", !"air.arg_type_name", !"{a}", !"air.arg_name", !"a"}}
!32 = !{{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.{second}", !"air.arg_type_name", !"{b}", !"air.arg_name", !"b"}}"#,
        a = ty(first),
        b = ty(second),
    )
}

/// A load through a `select` of two adjacent members' addresses reads a run of members. A run of
/// two sampled members is one heap handle and compiles; a run of a sampled and a `write` member, in
/// either order, is refused (`ArgumentBufferTextures`, `NotImplemented`): its members' accesses
/// differ, and no one of them is the load's. Compiled on `nvidia-rtx50-linux`.
#[test]
fn a_select_of_members_of_two_accesses_stays_refused() {
    let body = format!(
        "  %pa = getelementptr inbounds i8, ptr addrspace(2) %top, i64 0
  %pb = getelementptr inbounds i8, ptr addrspace(2) %top, i64 8
  %pick = icmp ne i32 %odd, 0
  %pt = select i1 %pick, ptr addrspace(2) %pa, ptr addrspace(2) %pb
  %tex = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
{READ}"
    );
    let p = profile("nvidia-rtx50-linux").expect("profile");
    for (first, second, refused) in [
        ("sample", "sample", false),
        ("sample", "write", true),
        ("write", "sample", true),
    ] {
        let layout = two_members(first, second);
        let Some(bc) = kernel("run", &body, &layout, "ptr addrspace(2)") else {
            return;
        };
        match (refused, compile(&bc, "k", &p)) {
            (true, Err(Error::Unsupported(u))) => {
                assert_eq!(
                    u.feature,
                    Feature::ArgumentBufferTextures,
                    "{first}, {second}"
                );
            }
            (true, other) => panic!(
                "{first}, {second}: expected a refusal, got {:?}",
                other.map(|_| ())
            ),
            (false, Ok(_)) => {}
            (false, Err(e)) => panic!("{first}, {second}: {e}"),
        }
    }
}
