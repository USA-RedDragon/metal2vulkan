//! A fragment input whose interpolation is a sampling key before `air.flat` reads as flat.
//!
//! The owned fixture `fragment_converter_flat_integer` writes an integer varying's interpolation
//! as Apple's Metal shader converter does: `air.center` then `air.flat`. `llvm-as` assembles the
//! fixture; a missing tool skips visibly.

use crate::pipeline::testing::{
    compile, fixtures_dir, link_and_validate, llvm_assemble, profile, AssembleError,
};

/// The fragment function compiles, links and validates.
#[test]
fn a_sampling_key_beside_flat_compiles() {
    let path = fixtures_dir().join("fragment_converter_flat_integer.ll");
    let bc = match llvm_assemble(&path) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the fixture: {why}"),
    };
    let p = profile("nvidia-rtx50-linux").expect("profile");
    let a = compile(&bc, "converter_flat_integer", &p).unwrap_or_else(|e| panic!("{e}"));
    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("L3: {e}"));
}
