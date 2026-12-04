//! A texture read from the descriptor heap of Apple's Metal shader converter, end to end.
//!
//! The owned fixture `kernel_converter_descriptor_heap` (hand-written in the converter's form)
//! reaches its textures through the top-level argument buffer, an `air.indirect_buffer` whose
//! `air.struct_type_info` is empty: a descriptor heap address loaded from its first word, and a
//! texture loaded from the heap at an index the program computes. No layout names the member, so
//! the handle is a heap handle whose access is the one its operations state.
//!
//! `llvm-as` assembles the fixture; a missing tool skips visibly.

use crate::pipeline::testing::{
    compile, fixtures_dir, link_and_validate, llvm_assemble, profile, AssembleError,
};

fn fixture() -> Option<Vec<u8>> {
    match llvm_assemble(&fixtures_dir().join("kernel_converter_descriptor_heap.ll")) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => {
            panic!("llvm-as rejected kernel_converter_descriptor_heap: {why}")
        }
    }
}

/// A texture read through a descriptor loaded from a heap with no layout compiles, links and
/// validates.
#[test]
fn a_texture_read_from_the_heap_at_a_run_time_index_compiles() {
    let Some(bc) = fixture() else { return };
    let p = profile("nvidia-rtx50-linux").expect("profile");
    let a = compile(&bc, "heap_texture_read", &p).unwrap_or_else(|e| panic!("{e}"));
    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("L3: {e}"));
}

/// A texture written through such a descriptor compiles, links and validates.
#[test]
fn a_texture_written_through_the_heap_compiles() {
    let Some(bc) = fixture() else { return };
    let p = profile("nvidia-rtx50-linux").expect("profile");
    let a = compile(&bc, "heap_texture_write", &p).unwrap_or_else(|e| panic!("{e}"));
    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("L3: {e}"));
}
