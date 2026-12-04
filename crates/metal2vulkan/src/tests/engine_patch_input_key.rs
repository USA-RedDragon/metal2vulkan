//! A post-tessellation vertex function whose patch input locations carry their user key compiles.
//!
//! AIR 2.1 writes `generated(__air_placeholder__)` after the location of an `air.patch_input` and
//! of each `air.patch_control_point_input` field. The owned fixture `vertex_patch_input_user_key`
//! carries both. `llvm-as` assembles the fixture; a missing tool skips visibly.

use crate::error::{Error, RuntimeInput};
use crate::pipeline::testing::{compile, fixtures_dir, llvm_assemble, profile, AssembleError};

/// The function decodes and binds `tag` by its location: it asks for that attribute's vertex
/// descriptor, as one without the key does.
#[test]
fn a_patch_input_with_its_user_key_decodes_and_binds_by_location() {
    let path = fixtures_dir().join("vertex_patch_input_user_key.ll");
    let bc = match llvm_assemble(&path) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the fixture: {why}"),
    };
    let p = profile("nvidia-rtx50-linux").expect("profile");
    match compile(&bc, "patch_input_user_key", &p) {
        Err(Error::NeedsInput(RuntimeInput::VertexDescriptor { attribute: 2 })) => {}
        other => panic!(
            "expected a request for attribute 2's descriptor, got {:?}",
            other.map(|_| ())
        ),
    }
}
